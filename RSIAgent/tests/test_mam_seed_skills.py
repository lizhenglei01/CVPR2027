import tempfile
import unittest
from pathlib import Path

from config.settings import Config
from mam.controller import Controller
from mam.seed_skills import SeedSkillRetriever
from mam.smoke import FakeInstaller, FakeVM
from mam.store import VersionStore
from mam.types import MAMConfig


class SeedSkillTests(unittest.TestCase):
    def test_retrieves_only_matching_local_skills_and_keeps_source_immutable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "ubuntu"
            skill = root / "libreoffice_calc" / "make-chart"
            skill.mkdir(parents=True)
            original = "---\nname: make-chart\ndescription: Create charts in LibreOffice Calc\n---\n## Procedure\nCreate chart and verify it.\n"
            (skill / "SKILL.md").write_text(original)
            result = SeedSkillRetriever([str(root)], min_score=.1).retrieve(
                "Use LibreOffice Calc to create a chart")
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0].name, "make-chart")
            self.assertEqual((skill / "SKILL.md").read_text(), original)

    def test_excludes_domain_routing_guide(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "ubuntu"
            root.mkdir(parents=True)
            (root / "multi_apps").mkdir()
            (root / "multi_apps" / "SKILL.md").write_text("routing guide")
            self.assertEqual(SeedSkillRetriever([str(root)]).index(), [])

    def test_seed_options_are_disabled_by_default(self):
        config = MAMConfig.load()
        self.assertFalse(config.seed_library_enabled)
        self.assertTrue(config.seed_review_required)

    def test_supports_skill_evo_markdown_packages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "skills"
            root.mkdir(parents=True)
            (root / "writer-format.md").write_text(
                "---\nname: writer-format\ndomain: libreoffice_writer\n"
                "description: Format Writer paragraphs\n---\n# Steps\nFormat and verify.")
            result = SeedSkillRetriever([str(root)], min_score=.1).retrieve(
                "Format a LibreOffice Writer paragraph")
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0].application, "libreoffice_writer")

    def test_catalog_reads_published_multiline_descriptions_and_distinct_file_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "skills"
            root.mkdir()
            original = ('---\n  name: move-layer\n  description: >\n'
                        '    Reposition a regular GIMP layer.\n'
                        '  Verify the final spatial relationship before finishing.\n'
                        '  domain: gimp\n  ---\n## Steps\nMove and verify.\n')
            (root / 'move-layer.md').write_text(original)
            (root / 'convert-media.md').write_text('## Steps\nConvert and verify media files.')
            rows = {row.name: row for row in SeedSkillRetriever([str(root)]).index()}
            self.assertEqual(set(rows), {'move-layer', 'convert-media'})
            self.assertEqual(rows['move-layer'].description,
                             'Reposition a regular GIMP layer. '
                             'Verify the final spatial relationship before finishing.')
            self.assertEqual(rows['move-layer'].application, 'gimp')
            self.assertEqual((root / 'move-layer.md').read_text(), original)

    def test_reviewed_seed_is_initial_context_not_pending_evolution(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "ubuntu" / "libreoffice_writer" / "format"
            source.mkdir(parents=True)
            (source / "SKILL.md").write_text(
                "---\nname: format\ndescription: Format LibreOffice Writer paragraphs\n---\n"
                "## Preconditions\nWriter is open.\n## Procedure\nFormat paragraphs.\n"
                "## Validation\nReopen and inspect the document.\n")
            run_root = Path(directory) / "run"
            config = Config(model="test", max_iters=20, max_resumes=1,
                            independent_verify=False, inspect_extension=0,
                            max_inspect_extensions=0, strict_one_action=False)
            mam = MAMConfig(seed_library_enabled=True, seed_review_required=False,
                            seed_roots=[str(Path(directory) / "ubuntu")])
            vm = FakeVM()
            controller = Controller("Format LibreOffice Writer paragraphs", vm, config,
                                    run_root / "mam", mam)
            controller.installer = FakeInstaller(vm, controller.store)
            decision = controller({"kind": "attempt_start", "iters": 0, "remaining": 20})
            self.assertIn("MAM active skill version", decision["feedback"])
            self.assertIsNotNone(controller.store.active()["skill"])
            self.assertIsNone(controller.pending)
            rows = [(line and __import__("json").loads(line)) for line in
                    (controller.store.root / "events.jsonl").read_text().splitlines()]
            loaded = next(row for row in rows if row["kind"] == "seed_skill_loaded_and_active")
            self.assertTrue(loaded["behavior_confirmed"])
            self.assertFalse(loaded["pending_behavior_validation"])

    def test_seed_retriever_labels_a_evolve_as_osworld(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "a-evolve" / "seed_workspaces" / "osworld" / "skills"
            skill = root / "gui-navigation"
            skill.mkdir(parents=True)
            (skill / "SKILL.md").write_text(
                "---\nname: gui-navigation\ndescription: Navigate GUI menus\n---\nsteps")
            result = SeedSkillRetriever([str(root.parent.parent.parent.parent)], min_score=.01).index()
            self.assertEqual(result[0].application, "osworld")


if __name__ == "__main__":
    unittest.main()
