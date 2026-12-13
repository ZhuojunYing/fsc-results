"""Exercise the portable entry points with synthetic controllers and banks."""

from contextlib import redirect_stderr
import io as streams
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from memory_only import main as memory, matched
from model import evaluation, grouped, io, quadratic, study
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
            "model": ("plan", "train", "evaluate"),
            "memory_only": ("plan", "register", "prepare", "fit", "evaluate", "collect"),
            "sampling_only": ("plan", "register", "calibrate", "fit", "pool", "transfer", "summarize"),
        }
        for module, expected in commands.items():
            result = subprocess.run([sys.executable, "-m", module + ".main", "--help"],
                                    check=True, capture_output=True, text=True)
            for command in expected:
                self.assertIn(command, result.stdout)
        with redirect_stderr(streams.StringIO()) as captured, self.assertRaises(SystemExit):
            full.main(["evaluate", *options(config=CONFIG/"model/dense_quadratic.json",
                                            checkpoint="missing.npz")])
        self.assertIn("Missing input file", captured.getvalue())

    def test_native_fit_and_portable_checkpoint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "model.json"
            recipe = root / "recipe.json"
            io.write(cfg, {"model": dict(io.read(CONFIG/"model/dense_quadratic.json")["model"], K=2)})
            io.write(recipe, dict(settings=dict(
                training_worlds=12, training_world_seed=722, chunk=6, seconds=120,
                refresh_training_worlds=True, plans_per_move=3, protection_steps=2,
                joint_steps=2, plan_moves=6,
            ), milestones=[35, 65], checkpoint_trials=20,
                checkpoint_bank=dict(world=3, noise=4, policy=5, memory=6)))
            run = options(config=cfg, recipe=recipe, base_dir=root/"fit")
            selected = full.main(["train", *run])
            self.assertEqual(selected["status"], "complete")
            self.assertEqual(selected, full.main(["train", *run, "--resume"]))
            result = full.main(["evaluate", *options(config=cfg,
                checkpoint=study.slot_path(root/"fit", 4., 2, 1)/selected["selected"]["checkpoint"])])
            self.assertAlmostEqual(result["reward"] - .01 * result["observations"], result["utility"])

    def test_matched_replay_and_closed_loop(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root/"memory"
            output.mkdir()
            q = dict(namespace=25, base_dir=str(root/"base"), replay_multipliers={"4": {"2": 1, "3": 1}})
            io.write(output/"experiment.json", q)
            slots = [dict(index=i, sigma=4., K=K, seed=1) for i, K in enumerate((2, 3))]
            for row in slots:
                folder = study.slot_path(q["base_dir"], 4., row["K"], 1)
                folder.mkdir(parents=True)
                io.write(folder/"run.json", {"model": row})
                t = quadratic.Task("bandit3", .01, 30, sigma=4., quadrature_order=128)
                checkpoint = folder/"selected.npz"
                quadratic.initial(t, row["K"], 1).save(checkpoint)
                io.write(folder/"selection.json", dict(status="complete", test_used_for_selection=False,
                    selected=dict(checkpoint=checkpoint.name, sha256=io.sha(checkpoint))))

            shadow = dict(epochs=2, train_trials=80, checkpoint_trials=60, selection_trials=80,
                          test_trials=300, batch=16, checkpoint_every=1)
            run_closed = matched.closed_loop_training.run
            def run_small(path, initial, sd, family, table, steps, identity):
                return run_closed(path, initial, sd, family, table, 2, identity, standard=2)
            fits = [dict(index=idx, sigma=4., K=3, seed=1, donor_K=2,
                         source=0, reference=1, method=method)
                    for idx, method in enumerate(matched.METHODS)]
            plan = dict(sources=slots, fits=fits)
            with patch.dict(matched.STAGE_B, shadow), \
                    patch.object(matched.closed_loop_training, "run", side_effect=run_small), \
                    patch.object(matched, "plan", return_value=plan):
                io.write(output/"experiment.json", dict(q, **plan))
                io.write(output/"registration.json", {"sha256": io.sha(output/"experiment.json")})
                for row in slots:
                    memory.main(["prepare", *options(output_dir=output, index=row["index"])])
                table, _ = matched.arm_table(output, fits[1])
                self.assertEqual(table.A.shape, (29, 3, 3))
                for row in fits:
                    args = options(output_dir=output, index=row["index"])
                    self.assertEqual(memory.main(["fit", *args])["status"], "complete")
                    memory.main(["evaluate", *args, "--split", "validation"])
                memory.main(["prepare-test", *options(output_dir=output, index=0)])
                for row in fits:
                    report = memory.main(["evaluate", *options(output_dir=output, index=row["index"], split="test")])
                    self.assertTrue(report["certified"])
                    m = report["sampled"]
                    self.assertAlmostEqual(m["reward"]["mean"] - .01*m["N"]["mean"], m["J"]["mean"])
                self.assertEqual(memory.main(["collect", *options(output_dir=output)])["fits"], 2)

    def test_registered_designs_and_stage_b_allowances(self):
        plan = matched.plan()
        self.assertEqual(len(plan["sources"]), 50)
        self.assertEqual(len(plan["fits"]), 500)
        cell = [row for row in plan["fits"] if row["sigma"] == 6 and row["seed"] == 5 and row["method"] == "replay"]
        self.assertEqual({(row["donor_K"], row["K"]) for row in cell},
                         {(donor, receiver) for donor in study.CAPACITIES for receiver in study.CAPACITIES})
        recipe = io.read(CONFIG/"memory_only/matched.json")["replay_multipliers"]
        self.assertEqual(recipe["4"], {"4": 4, "8": 4, "16": 4, "32": 1, "64": 1})
        self.assertEqual(recipe["6"], {"4": 1, "8": 4, "16": 1, "32": 1, "64": 1})

        design = sampling.design
        actors, starts, cells = design.grid(design.sources(), design.split())
        self.assertEqual((len(actors), len(starts), len(cells)), (24, 72, 1800))
        for actor in actors:
            self.assertFalse(set(actor["train"]) & set(actor["heldout"]))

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

    def test_stationary_cache_and_pooled_selection(self):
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
                calibration.calibrate(source, folder, pooled=True)
                row = dict(index=index, K=2, sigma=4., seed=seed, source=source.name,
                           features=f"{folder.name}/frozen.npz", calibration_receipt=f"{folder.name}/calibration.json",
                           banks=dict(checkpoint_f0=50+index, validation_f0=80+index, test=120+index))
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

    def test_grouped_feature_gradient(self):
        from model.environment import task
        from model.occupancy import population
        from model.routers import Controller
        from model.initialization import factor
        from sampling_only import features, training

        t = task(4.)
        q = quadratic.initial(t, 4, 7)
        c = Controller(q.pi, q.parameters, q.tau, "quadratic", 4., q_override=q.q)
        worlds, _ = population(t)
        arm, stop, _ = features.features(np.full(512, 1/512), worlds, t.reward_norm, 4.)
        arm = np.broadcast_to(arm, (4, *arm.shape))
        stop = np.broadcast_to(stop, (4, len(stop)))
        conventional = training.functions(feature_fit.RUNTIME, t, 4)
        bounded = grouped.feature_functions(feature_fit.RUNTIME, t, 4)
        weights = features.initial_weights()
        args = (c.q, arm, stop, factor(c.pi)[2], c.tau)
        (value, grad), (expected, reference) = [f["vg"](weights, *args) for f in (bounded, conventional)]
        np.testing.assert_allclose(value, expected, atol=1e-10, rtol=0)
        for key in grad:
            np.testing.assert_allclose(grad[key], reference[key], atol=1e-10, rtol=1e-8)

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
