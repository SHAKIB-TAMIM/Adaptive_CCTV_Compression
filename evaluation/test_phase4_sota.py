import unittest

import numpy as np

import phase4_sota as phase4
from validate_bd import bd_rate_independent


class Yuv420pReconstructionTests(unittest.TestCase):
    def make_frame(self, width=8, height=6):
        y = np.arange(width * height, dtype=np.uint8).reshape(height, width)
        u = (np.arange(width * height // 4, dtype=np.uint8) + 40).reshape(
            height // 2, width // 2)
        v = (np.arange(width * height // 4, dtype=np.uint8) + 160).reshape(
            height // 2, width // 2)
        return np.concatenate((y.reshape(-1), u.reshape(-1), v.reshape(-1)))

    def test_i420_dimensions_and_buffer_length_are_validated(self):
        self.assertEqual(phase4.yuv420p_frame_size(8, 6), 72)
        with self.assertRaises(ValueError):
            phase4.yuv420p_frame_size(7, 6)
        with self.assertRaises(ValueError):
            phase4.yuv420p_planes(np.zeros(71, dtype=np.uint8), 8, 6)
        with self.assertRaises(ValueError):
            phase4.yuv420p_to_bgr(np.zeros(71, dtype=np.uint8), 8, 6)

    def test_plane_views_follow_standard_planar_i420_layout(self):
        frame = self.make_frame()
        y, u, v = phase4.yuv420p_planes(frame, 8, 6)
        np.testing.assert_array_equal(y.reshape(-1), frame[:48])
        np.testing.assert_array_equal(u.reshape(-1), frame[48:60])
        np.testing.assert_array_equal(v.reshape(-1), frame[60:72])

    def test_roi_restores_luma_and_covering_chroma_cells(self):
        src = self.make_frame()
        out = np.zeros_like(src)
        phase4.paste_roi_yuv(out, src, [{"bbox": [1, 1, 5, 5]}], 8, 6)
        out_y, out_u, out_v = phase4.yuv420p_planes(out, 8, 6)
        src_y, src_u, src_v = phase4.yuv420p_planes(src, 8, 6)
        np.testing.assert_array_equal(out_y[1:5, 1:5], src_y[1:5, 1:5])
        np.testing.assert_array_equal(out_u[0:3, 0:3], src_u[0:3, 0:3])
        np.testing.assert_array_equal(out_v[0:3, 0:3], src_v[0:3, 0:3])
        self.assertTrue(np.all(out_u[3:, :] == 0))
        self.assertTrue(np.all(out_v[3:, :] == 0))

    def test_roi_clipping_and_empty_boxes_do_not_corrupt_planes(self):
        src = self.make_frame()
        out = np.zeros_like(src)
        phase4.paste_roi_yuv(
            out, src, [{"bbox": [-5, -4, 3, 3]}, {"bbox": [7, 2, 6, 4]}], 8, 6)
        out_y, out_u, out_v = phase4.yuv420p_planes(out, 8, 6)
        src_y, src_u, src_v = phase4.yuv420p_planes(src, 8, 6)
        np.testing.assert_array_equal(out_y[:3, :3], src_y[:3, :3])
        np.testing.assert_array_equal(out_u[:2, :2], src_u[:2, :2])
        np.testing.assert_array_equal(out_v[:2, :2], src_v[:2, :2])
        self.assertEqual(int(out_y[5, 7]), 0)
        with self.assertRaises(ValueError):
            phase4.paste_roi_yuv(np.zeros(70, dtype=np.uint8), src, [], 8, 6)

    def test_protection_dilation_matches_mask_for_luma_and_chroma(self):
        src = self.make_frame(width=12, height=10)
        out = np.zeros_like(src)
        boxes = [{"bbox": [3, 2, 8, 7]}, {"bbox": [7, 4, 11, 9]}]
        core, protected, ring = phase4.roi_metric_masks(boxes, 12, 10, dilate=2)
        phase4.paste_roi_yuv(out, src, boxes, 12, 10, dilate=2)
        out_y, out_u, out_v = phase4.yuv420p_planes(out, 12, 10)
        src_y, src_u, src_v = phase4.yuv420p_planes(src, 12, 10)
        np.testing.assert_array_equal(out_y[protected], src_y[protected])
        np.testing.assert_array_equal(out_y[~protected], 0)
        chroma_protected = protected.reshape(5, 2, 6, 2).any(axis=(1, 3))
        np.testing.assert_array_equal(out_u[chroma_protected], src_u[chroma_protected])
        np.testing.assert_array_equal(out_v[chroma_protected], src_v[chroma_protected])
        np.testing.assert_array_equal(out_u[~chroma_protected], 0)
        np.testing.assert_array_equal(out_v[~chroma_protected], 0)
        self.assertFalse(np.any(core & ~protected))
        np.testing.assert_array_equal(ring, protected & ~core)
        self.assertTrue(np.any(ring))

    def test_metric_masks_clip_expanded_boxes_to_frame(self):
        core, protected, ring = phase4.roi_metric_masks(
            [{"bbox": [0, 0, 2, 2]}, {"bbox": [7, 5, 8, 6]}],
            8, 6, dilate=2)
        self.assertTrue(np.all(protected[:4, :4]))
        self.assertTrue(protected[3, 6])
        self.assertEqual(int(core.sum()), 5)
        self.assertEqual(int((protected & ~core).sum()), int(ring.sum()))
        self.assertEqual(int(protected.sum()), 25)

    def test_reconstructed_frame_shape_roi_and_noop_scale(self):
        src = self.make_frame()
        boxes = [{"bbox": [1, 1, 5, 5]}]
        unchanged = phase4.reconstruct_yuv420p_frame(src, 8, 6, boxes, 1.0)
        np.testing.assert_array_equal(unchanged, src)

        reconstructed = phase4.reconstruct_yuv420p_frame(src, 8, 6, boxes, 0.5)
        self.assertEqual(reconstructed.shape, (72,))
        self.assertEqual(reconstructed.dtype, np.uint8)
        self.assertFalse(np.array_equal(reconstructed, src))
        out_y, out_u, out_v = phase4.yuv420p_planes(reconstructed, 8, 6)
        src_y, src_u, src_v = phase4.yuv420p_planes(src, 8, 6)
        np.testing.assert_array_equal(out_y[1:5, 1:5], src_y[1:5, 1:5])
        np.testing.assert_array_equal(out_u[0:3, 0:3], src_u[0:3, 0:3])
        np.testing.assert_array_equal(out_v[0:3, 0:3], src_v[0:3, 0:3])
        with self.assertRaises(ValueError):
            phase4.reconstruct_yuv420p_frame(src, 8, 6, boxes, 0.0)

    def test_reconstruction_restores_the_configured_metric_margin(self):
        src = self.make_frame(width=12, height=10)
        boxes = [{"bbox": [3, 2, 8, 7]}]
        reconstructed = phase4.reconstruct_yuv420p_frame(
            src, 12, 10, boxes, 0.35, roi_dilate=2)
        _, protected, _ = phase4.roi_metric_masks(boxes, 12, 10, dilate=2)
        src_y, src_u, src_v = phase4.yuv420p_planes(src, 12, 10)
        out_y, out_u, out_v = phase4.yuv420p_planes(reconstructed, 12, 10)
        np.testing.assert_array_equal(out_y[protected], src_y[protected])
        chroma_protected = protected.reshape(5, 2, 6, 2).any(axis=(1, 3))
        np.testing.assert_array_equal(out_u[chroma_protected], src_u[chroma_protected])
        np.testing.assert_array_equal(out_v[chroma_protected], src_v[chroma_protected])

    def test_proposed_scale_is_fixed_by_risk_not_target_rate(self):
        self.assertEqual(phase4.proposed_bg_scale(0.2, 1), 0.35)
        self.assertEqual(phase4.proposed_bg_scale(0.5, 1), 0.60)
        self.assertEqual(phase4.proposed_bg_scale(0.9, 1), 1.00)
        self.assertEqual(phase4.proposed_bg_scale(0.2, 0), 1.00)

    def test_roi_metrics_use_union_mask_without_duplicate_overlap(self):
        mask = phase4.dilated_union_mask(
            [{"bbox": [0, 0, 4, 4]}, {"bbox": [2, 2, 6, 6]}], 8, 8, dilate=0)
        self.assertEqual(int(mask.sum()), 28)
        original = np.zeros((8, 8, 3), dtype=np.uint8)
        recon = original.copy()
        recon[0, 0] = 255
        recon[7, 7] = 255
        ssim_map = np.ones((8, 8), dtype=np.float32)
        roi_psnr, roi_ssim = phase4.masked_metrics(original, recon, mask, ssim_map)
        self.assertAlmostEqual(roi_psnr, 10 * np.log10(28), places=5)
        self.assertEqual(roi_ssim, 1.0)
        self.assertEqual(phase4.masked_metrics(original, recon, np.zeros_like(mask),
                                               ssim_map), (None, None))

    def test_bd_rate_sign_is_positive_for_more_bits_at_same_quality(self):
        quality = [20, 25, 30, 35]
        rates = [100, 200, 400, 800]
        higher_rate = [rate * 1.5 for rate in rates]
        value, info = bd_rate_independent(quality, rates, quality, higher_rate)
        self.assertTrue(info["ok"])
        self.assertAlmostEqual(value, 50.0, places=1)


if __name__ == "__main__":
    unittest.main()
