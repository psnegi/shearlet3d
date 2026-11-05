# SPDX-License-Identifier: MIT OR Apache-2.0
"""Consumer regressions for scientific reports, independent of transform internals."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools.validation.compare import compare_archives, compare_arrays, image_metrics, quality_gate


class ScientificReportTests(unittest.TestCase):
    def test_unsigned_metric_subtraction_and_volume_definition(self):
        clean=np.ones((2,3,4),dtype=np.uint8)
        observed=np.full(clean.shape,2,dtype=np.uint8)
        report=image_metrics(clean,observed)
        volume=report["volume"]
        self.assertEqual(volume["rmse"],1)
        self.assertAlmostEqual(volume["frobenius_error"],np.sqrt(24))
        self.assertEqual(volume["snr_db"],0)
        self.assertAlmostEqual(volume["psnr_db"],48.1308036086791)
        self.assertEqual(len(report["per_frame"]),4)
        self.assertEqual(report["per_frame"][3]["frame_one_based"],4)
        nonuniform=observed.astype(np.float64)
        nonuniform[:,:,0]=clean[:,:,0]
        expected_mse=float(np.sum((nonuniform-clean.astype(float))**2))/clean.size
        self.assertEqual(image_metrics(clean,nonuniform)["volume"]["mse"],expected_mse)

    def test_infinite_and_undefined_metrics_are_strict_json_states(self):
        zeros=np.zeros((2,3,4))
        report=image_metrics(zeros,zeros)
        self.assertEqual(report["volume"]["psnr_db"],{"state":"positive-infinity"})
        self.assertEqual(report["volume"]["snr_db"],{"state":"undefined"})
        json.dumps(report,allow_nan=False)

    def test_fourier_scaling_is_comparison_only_and_retains_raw_norm(self):
        expected=np.zeros((2,2),dtype=np.complex128)
        observed=expected+1.5e-9
        spatial=compare_arrays(expected,observed,input_peak=1,dtype="f64")
        fourier=compare_arrays(expected,observed,input_peak=1,dtype="f64",fourier=True)
        self.assertFalse(spatial["passed"])
        self.assertTrue(fourier["passed"])
        self.assertAlmostEqual(fourier["raw_l2"],3e-9,places=18)
        self.assertEqual(fourier["normalization"],2)
        np.testing.assert_array_equal(observed,expected+1.5e-9)

    def test_spatial_input_does_not_receive_fourier_band_normalization(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            zeros=np.zeros((2,2))
            np.savez(root/"reference.npz",input=zeros,band_0=zeros.astype(complex),reconstruction=zeros)
            np.savez(root/"native.npz",input=zeros+1.5e-9,band_0=zeros.astype(complex)+1.5e-9,reconstruction=zeros)
            report=compare_archives(root/"reference.npz",root/"native.npz",input_peak=1,dtype="f64",fourier=True)
            self.assertFalse(report["passed"])
            self.assertFalse(report["arrays"]["input"]["passed"])
            self.assertTrue(report["arrays"]["band_0"]["passed"])

    def test_exact_coordinate_gate_and_declared_unpaired_diagnostics(self):
        expected=np.arange(8,dtype=np.uint64).reshape(2,2,2)
        changed=expected.copy(); changed[1,1,1]+=1
        self.assertFalse(compare_arrays(expected,changed,input_peak=1e12,dtype="f32",exact=True)["passed"])
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            np.savez(root/"reference.npz",kernel_0_0=np.ones((2,2,2)))
            np.savez(root/"native.npz",kernel_0_0=np.ones((2,2,2)),mask_0_0=np.ones((2,2,2)))
            report=compare_archives(root/"reference.npz",root/"native.npz",input_peak=1,dtype="f64",allowed_diagnostic_prefixes=("mask_",))
            self.assertTrue(report["passed"])
            self.assertIn("mask_0_0",report["unpaired_diagnostics"])
            np.savez(root/"native.npz",kernel_0_0=np.ones((2,2,2)),unexpected=np.array([1]))
            self.assertFalse(compare_archives(root/"reference.npz",root/"native.npz",input_peak=1,dtype="f64",allowed_diagnostic_prefixes=("mask_",))["passed"])

    def test_final_quality_gate_is_distinct_from_continuous_array_tolerance(self):
        reference={"volume":{"psnr_db":30.0}}
        self.assertTrue(quality_gate(reference,{"volume":{"psnr_db":29.95}})["passed"])
        self.assertFalse(quality_gate(reference,{"volume":{"psnr_db":29.94}})["passed"])
        self.assertTrue(quality_gate(reference,{"volume":{"psnr_db":31.0}})["passed"])
        self.assertFalse(quality_gate({"volume":{"psnr_db":{"state":"undefined"}}},{"volume":{"psnr_db":{"state":"undefined"}}})["passed"])


if __name__=="__main__":
    unittest.main()
