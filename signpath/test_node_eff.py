"""Tests for node_eff Python module."""

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from signpath.node_eff import NodeEff, NodeEffDict, load_node_effects, run_signpath


class TestNodeEff(unittest.TestCase):
    def test_node_eff_struct(self):
        eff = NodeEff(
            source_node="BECN1",
            classification="Activator",
            path_length=5,
            net_signs=(1,),
            paths=("BECN1-(+)->PIK3C3-(+)->UVRAG-(+)->RAB7A-(+)->Atphgo_mat-(+)->Autop_digestion",),
        )
        self.assertEqual(eff.source_node, "BECN1")
        self.assertEqual(eff.classification, "Activator")
        self.assertEqual(eff.path_length, 5)
        self.assertEqual(eff.net_signs, (1,))
        self.assertEqual(len(eff.paths), 1)
        # Direct string equality & str()
        self.assertEqual(str(eff), "Activator")
        self.assertEqual(eff, "Activator")
        self.assertNotEqual(eff, "Repressor")
        # Immutability & hashable
        self.assertIsInstance(hash(eff), int)
        with self.assertRaises(AttributeError):
            eff.classification = "Repressor"  # type: ignore

    def test_load_results_autop_digestion(self):
        csv_path = REPO_ROOT / "results" / "signpath_sept26_autop_digestion.csv"
        if csv_path.exists():
            d = load_node_effects(csv_path)
        else:
            model_path = REPO_ROOT / "model" / "autophagy_september26" / "Autophagy_and_apoptosis_Sept26.bnet"
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_csv = Path(tmpdir) / "signpath_sept26_autop_digestion.csv"
                run_signpath(model=model_path, target="Autop_digestion", output=tmp_csv)
                d = load_node_effects(tmp_csv)

        self.assertIsInstance(d, NodeEffDict)
        self.assertEqual(len(d), 118)

        # O(1) key lookups
        self.assertIn("MTOR", d)
        self.assertEqual(d["MTOR"].classification, "Repressor")
        self.assertEqual(d["MTOR"], "Repressor")
        self.assertEqual(d["MTOR"].path_length, 7)

        self.assertIn("BECN1", d)
        self.assertEqual(d["BECN1"].classification, "Activator")
        self.assertEqual(d["BECN1"], "Activator")
        self.assertEqual(d["BECN1"].path_length, 5)

        # Aggregation properties
        self.assertEqual(len(d.activators), 36)
        self.assertEqual(len(d.repressors), 25)
        self.assertEqual(len(d.ambiguous), 46)
        self.assertEqual(len(d.unreachable), 11)

        summary = d.summary()
        self.assertEqual(summary["Activator"], 36)
        self.assertEqual(summary["Repressor"], 25)

    def test_run_signpath_cli_integration(self):
        toy_path = REPO_ROOT / "signpath" / "testdata" / "toy.bnet"
        d = run_signpath(model=toy_path, target="T")
        self.assertIn("A", d)
        self.assertEqual(d["A"], "Ambiguous")
        self.assertEqual(d["B"], "Activator")
        self.assertEqual(d["D"], "Activator")
        self.assertEqual(d["K"], "Unreachable")

    def test_source_and_exclude_flags(self):
        toy_path = REPO_ROOT / "signpath" / "testdata" / "toy.bnet"
        # Excluding C removes the negative branch A-(-)->C->D->T, leaving A-(+)->B->D->T
        d = run_signpath(model=toy_path, target="T", source="A", exclude=["C"])
        self.assertEqual(list(d.keys()), ["A"])
        self.assertEqual(d["A"], "Activator")
        self.assertEqual(d["A"].path_length, 3)
        self.assertEqual(d["A"].paths, ("A-(+)->B-(+)->D-(+)->T",))

        # Excluding both B and C makes A unreachable
        d_unreach = run_signpath(model=toy_path, target="T", source="A", exclude=["B", "C"])
        self.assertEqual(d_unreach["A"], "Unreachable")
        self.assertIsNone(d_unreach["A"].path_length)


if __name__ == "__main__":
    unittest.main()
