"""
tests/test_rotation_giffer_coverage.py
Additional coverage tests for rotation_giffer.py:
- HAS_PIL import fallback
- setup_ui() branch when PIL is unavailable
- default save-path fallback when no current file is loaded
- transparent/HQ Pillow GIF-assembly path (frame capture + palette quantization)
- anti-aliasing enable/disable error branches
- generate_gif() top-level exception branch
- _orbit_camera() axis branches (X/Y global, roll, elevation, azimuth, unknown)
  and the degenerate-vector early returns
"""

# pylint: disable=missing-class-docstring,missing-function-docstring
# pylint: disable=too-few-public-methods,protected-access,invalid-name

import builtins
import importlib.util as importlib_util
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

# Reuse the exact same Qt-stub installation (and already-loaded plugin module)
# from test_rotation_giffer.py. Re-installing the stubs or reloading the
# module under a second name would leave rotation_giffer.py bound to a
# different QFileDialog/QMessageBox stub object than the one @patch()
# targets, silently breaking unpacking of getSaveFileName()'s return value.
import test_rotation_giffer as _base_test_module
from test_rotation_giffer import _load_module_direct

giffer_mod = _base_test_module.giffer_mod


class TestHasPilImportFallback(unittest.TestCase):
    """Verify HAS_PIL is set to False when the PIL import fails (lines 31-32)."""

    def test_has_pil_false_when_pil_missing(self):
        # Force `from PIL import Image` to fail *only* while the module body
        # executes, by intercepting the import at `builtins.__import__`.
        # Crucially this does NOT touch `sys.modules` or `sys.meta_path`, so
        # the process-wide real Pillow is left completely intact -- earlier
        # approaches that deleted PIL from sys.modules / installed a blocking
        # meta-path finder left a half-initialised `PIL.Image` behind on a
        # fresh CI runner (missing `fromarray`), breaking every later test
        # that assembles a real GIF.
        real_import = builtins.__import__

        def _blocked_import(name, *args, **kwargs):
            if name == "PIL" or name.startswith("PIL."):
                raise ImportError(f"blocked: {name}")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=_blocked_import):
            try:
                mod = _load_module_direct(
                    "rotation_giffer.py", "rotation_giffer_under_test_nopil"
                )
                self.assertFalse(mod.HAS_PIL)
            finally:
                sys.modules.pop("rotation_giffer_under_test_nopil", None)

        # Real Pillow was never disturbed; confirm it for the tests that follow.
        from PIL import Image as _RealImage  # pylint: disable=import-outside-toplevel
        self.assertTrue(hasattr(_RealImage, "fromarray"))


class TestSetupUiWithoutPil(unittest.TestCase):
    """Verify setup_ui() disables transparency/HQ options when PIL is absent
    (lines 131-134)."""

    def test_setup_ui_disables_transparency_and_hq_without_pil(self):
        with patch.object(giffer_mod, "HAS_PIL", False):
            context = MagicMock()
            dialog = giffer_mod.GifferDialog(context)

            dialog.transparency_check.setEnabled.assert_any_call(False)
            dialog.transparency_check.setChecked.assert_any_call(False)
            dialog.hq_check.setEnabled.assert_any_call(False)
            dialog.transparency_check.setToolTip.assert_called_once()
            tooltip_args = dialog.transparency_check.setToolTip.call_args[0]
            self.assertIn("Pillow", tooltip_args[0])


class TestGenerateGifDefaultPathFallback(unittest.TestCase):
    """Verify the default save path falls back to 'molecule<suffix>.gif' when
    no current file path is available (line 193)."""

    def setUp(self):
        self.context = MagicMock()
        self.dialog = giffer_mod.GifferDialog(self.context)
        self.dialog.axis_combo = MagicMock()
        self.dialog.angle_spin = MagicMock()
        self.dialog.frames_spin = MagicMock()
        self.dialog.fps_spin = MagicMock()
        self.dialog.transparency_check = MagicMock()
        self.dialog.hq_check = MagicMock()
        self.dialog.inverse_check = MagicMock()
        self.dialog.accept = MagicMock()

    @patch("PySide6.QtWidgets.QFileDialog.getSaveFileName")
    def test_default_path_fallback_no_main_window_file(self, mock_get_save):
        self.context.current_molecule = MagicMock()
        # No main window / no init_manager.current_file_path -> falls through.
        mw = MagicMock()
        mw.init_manager.current_file_path = None
        self.context.get_main_window.return_value = mw

        self.dialog.axis_combo.currentIndex.return_value = 0  # -> "_ZRot"
        mock_get_save.return_value = ("", "")  # cancel immediately after path calc

        self.dialog.generate_gif()

        mock_get_save.assert_called_once()
        args, _ = mock_get_save.call_args
        self.assertEqual(args[2], "molecule_ZRot.gif")

    @patch("PySide6.QtWidgets.QFileDialog.getSaveFileName")
    def test_default_path_fallback_no_main_window(self, mock_get_save):
        self.context.current_molecule = MagicMock()
        self.context.get_main_window.return_value = None

        self.dialog.axis_combo.currentIndex.return_value = 5  # -> "_AzimRot"
        mock_get_save.return_value = ("", "")

        self.dialog.generate_gif()

        args, _ = mock_get_save.call_args
        self.assertEqual(args[2], "molecule_AzimRot.gif")


def _make_rgba_frame(alpha_value):
    """Build a tiny 4x4 RGBA numpy frame with a uniform alpha channel."""
    arr = np.zeros((4, 4, 4), dtype=np.uint8)
    arr[:, :, 0] = 200  # R
    arr[:, :, 1] = 100  # G
    arr[:, :, 2] = 50   # B
    arr[:, :, 3] = alpha_value  # A
    return arr


class TestGenerateGifTransparentPillowPath(unittest.TestCase):
    """Exercise the real Pillow transparent-GIF assembly path (use_transparency
    and HAS_PIL are both True) -- lines 236-257, plus the anti-aliasing
    enable/disable branches around it."""

    def setUp(self):
        self.context = MagicMock()
        self.dialog = giffer_mod.GifferDialog(self.context)
        self.dialog.axis_combo = MagicMock()
        self.dialog.angle_spin = MagicMock()
        self.dialog.frames_spin = MagicMock()
        self.dialog.fps_spin = MagicMock()
        self.dialog.transparency_check = MagicMock()
        self.dialog.hq_check = MagicMock()
        self.dialog.inverse_check = MagicMock()
        self.dialog.accept = MagicMock()

        self.context.current_molecule = MagicMock()
        mw = MagicMock()
        mw.init_manager.current_file_path = None
        self.context.get_main_window.return_value = mw

        self.dialog.axis_combo.currentIndex.return_value = 0
        self.dialog.angle_spin.value.return_value = 360
        self.dialog.frames_spin.value.return_value = 3
        self.dialog.fps_spin.value.return_value = 10
        self.dialog.inverse_check.isChecked.return_value = False

        self.plotter = MagicMock()
        self.context.plotter = self.plotter
        self.plotter.camera_position = ((0, 0, 10), (0, 0, 0), (0, 1, 0))
        self.plotter.camera.position = (0, 0, 10)
        self.plotter.camera.up = (0, 1, 0)
        self.plotter.camera.focal_point = (0, 0, 0)

        # Alternate alpha per call so the HQ mask-paste path has something
        # interesting to threshold.
        self._frame_alphas = [255, 10, 200]
        self._call_idx = 0

        def _screenshot(*args, **kwargs):  # pylint: disable=unused-argument
            alpha = self._frame_alphas[self._call_idx % len(self._frame_alphas)]
            self._call_idx += 1
            return _make_rgba_frame(alpha)

        self.plotter.screenshot.side_effect = _screenshot
        self.plotter.renderer._render_passes._ssaa_pass = None

        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.out_path = os.path.join(self.tmpdir.name, "out.gif")

    @patch("PySide6.QtWidgets.QFileDialog.getSaveFileName")
    def test_transparent_hq_pillow_path_writes_real_gif(self, mock_get_save):
        mock_get_save.return_value = (self.out_path, "GIF Files (*.gif)")
        self.dialog.transparency_check.isChecked.return_value = True
        self.dialog.hq_check.isChecked.return_value = True

        self.dialog.generate_gif()

        self.plotter.enable_anti_aliasing.assert_called_once_with('ssaa')
        self.assertEqual(self.plotter.screenshot.call_count, 3)
        self.assertTrue(os.path.exists(self.out_path))
        self.assertGreater(os.path.getsize(self.out_path), 0)
        self.dialog.accept.assert_called_once()
        self.plotter.render.assert_called()

    @patch("PySide6.QtWidgets.QFileDialog.getSaveFileName")
    def test_transparent_no_hq_pillow_path_writes_real_gif(self, mock_get_save):
        mock_get_save.return_value = (self.out_path, "GIF Files (*.gif)")
        self.dialog.transparency_check.isChecked.return_value = True
        self.dialog.hq_check.isChecked.return_value = False

        self.dialog.generate_gif()

        self.plotter.enable_anti_aliasing.assert_not_called()
        self.assertEqual(self.plotter.screenshot.call_count, 3)
        self.assertTrue(os.path.exists(self.out_path))
        self.dialog.accept.assert_called_once()

    @patch("PySide6.QtWidgets.QFileDialog.getSaveFileName")
    def test_anti_aliasing_enable_failure_is_logged_and_swallowed(self, mock_get_save):
        mock_get_save.return_value = (self.out_path, "GIF Files (*.gif)")
        self.dialog.transparency_check.isChecked.return_value = True
        self.dialog.hq_check.isChecked.return_value = True
        self.plotter.enable_anti_aliasing.side_effect = RuntimeError("no ssaa support")

        # Should not raise -- the failure is caught and logged, generation continues.
        self.dialog.generate_gif()

        self.plotter.enable_anti_aliasing.assert_called_once_with('ssaa')
        self.assertTrue(os.path.exists(self.out_path))
        self.dialog.accept.assert_called_once()

    @patch("PySide6.QtWidgets.QFileDialog.getSaveFileName")
    def test_disable_anti_aliasing_failure_is_logged_and_swallowed(self, mock_get_save):
        mock_get_save.return_value = (self.out_path, "GIF Files (*.gif)")
        self.dialog.transparency_check.isChecked.return_value = True
        self.dialog.hq_check.isChecked.return_value = True
        # render_window must be truthy for disable_anti_aliasing() to be attempted.
        self.plotter.render_window = MagicMock()
        self.plotter.disable_anti_aliasing.side_effect = RuntimeError("cannot disable")

        # Should not raise -- caught/logged in the finally block.
        self.dialog.generate_gif()

        self.plotter.disable_anti_aliasing.assert_called_once()
        self.dialog.accept.assert_called_once()
        # Camera restore still happens even though disabling AA failed.
        self.plotter.render.assert_called()


class FakeAntiAliasingPlotter(MagicMock):
    """Plotter whose anti-aliasing calls act like PyVista's."""

    def set_up(self, samples, ssaa, fxaa):
        self.samples = samples
        self.renderer._render_passes._ssaa_pass = object() if ssaa else None
        self.fxaa = fxaa
        self.render_window.GetMultiSamples.side_effect = lambda: self.samples
        self.render_window.SetMultiSamples.side_effect = self._set_samples
        self.renderer.GetUseFXAA.side_effect = lambda: self.fxaa
        self.renderer.SetUseFXAA.side_effect = self._set_fxaa
        self.enable_anti_aliasing.side_effect = self._enable
        self.disable_anti_aliasing.side_effect = self._disable

    def state(self):
        ssaa = self.renderer._render_passes._ssaa_pass is not None
        return (self.samples, ssaa, self.fxaa)

    def _set_samples(self, samples):
        self.samples = samples

    def _set_fxaa(self, on):
        self.fxaa = on

    def _enable(self, _kind):
        self.samples = 0
        self.renderer._render_passes._ssaa_pass = object()

    def _disable(self):
        self.samples = 0
        self.renderer._render_passes._ssaa_pass = None
        self.fxaa = False


class TestAntiAliasingIsRestored(unittest.TestCase):
    """The main view must look the same after a high-quality GIF."""

    def test_state_is_restored(self):
        for before in ((8, False, False), (0, True, False), (4, False, True)):
            with self.subTest(before=before):
                plotter = FakeAntiAliasingPlotter()
                plotter.set_up(*before)
                state = giffer_mod.read_anti_aliasing(plotter)
                plotter.enable_anti_aliasing("ssaa")
                self.assertEqual(plotter.state()[:2], (0, True))
                giffer_mod.restore_anti_aliasing(plotter, state)
                self.assertEqual(plotter.state(), before)


class TestGenerateGifRun(TestGenerateGifTransparentPillowPath):
    """Controls, cancelling and the file name around the frame loop."""

    # Do not run the inherited tests a second time.
    test_transparent_hq_pillow_path_writes_real_gif = None
    test_transparent_no_hq_pillow_path_writes_real_gif = None
    test_anti_aliasing_enable_failure_is_logged_and_swallowed = None
    test_disable_anti_aliasing_failure_is_logged_and_swallowed = None

    def setUp(self):
        super().setUp()
        self.dialog.btn_generate = MagicMock()
        self.dialog.transparency_check.isChecked.return_value = True
        self.dialog.hq_check.isChecked.return_value = True

    def _generate(self, path=None, on_frame=None, overwrite=True):
        shot = self.plotter.screenshot.side_effect

        def _screenshot(*args, **kwargs):
            if on_frame is not None:
                on_frame()
            return shot(*args, **kwargs)

        self.plotter.screenshot.side_effect = _screenshot
        box = giffer_mod.QMessageBox
        answer = box.StandardButton.Yes if overwrite else box.StandardButton.No
        with patch("PySide6.QtWidgets.QFileDialog.getSaveFileName") as mock_get_save, \
                patch("PySide6.QtWidgets.QMessageBox.question") as mock_question:
            mock_get_save.return_value = (path or self.out_path, "")
            mock_question.return_value = answer
            self.dialog.generate_gif()
        return mock_question

    def test_main_view_keeps_its_anti_aliasing(self):
        plotter = FakeAntiAliasingPlotter()
        plotter.set_up(8, False, False)
        plotter.camera_position = self.plotter.camera_position
        plotter.camera = self.plotter.camera
        plotter.screenshot.side_effect = self.plotter.screenshot.side_effect
        self.plotter = self.context.plotter = plotter
        self._generate()
        self.assertEqual(plotter.state(), (8, False, False))

    def test_second_run_cannot_start_inside_the_first(self):
        states = []

        def on_frame():
            states.append(self.dialog.btn_generate.setEnabled.call_args[0][0])
            self.dialog.generate_gif()

        self._generate(on_frame=on_frame)
        self.assertEqual(states, [False] * 3)
        self.assertEqual(self.plotter.screenshot.call_count, 3)
        self.dialog.btn_generate.setEnabled.assert_called_with(True)

    def test_cancel_stops_the_run_without_a_file(self):
        self._generate(on_frame=self.dialog.reject)
        self.assertEqual(self.plotter.screenshot.call_count, 1)
        self.assertFalse(os.path.exists(self.out_path))
        self.dialog.accept.assert_not_called()
        # A later run must not start as cancelled.
        self.plotter.screenshot.side_effect = lambda **_kw: _make_rgba_frame(255)
        self._generate()
        self.assertTrue(os.path.exists(self.out_path))

    def test_missing_extension_is_added(self):
        self._generate(path=self.out_path[:-4]).assert_not_called()
        self.assertGreater(os.path.getsize(self.out_path), 0)

    def test_added_extension_asks_before_replacing_a_file(self):
        with open(self.out_path, "wb") as fh:
            fh.write(b"old")
        self._generate(path=self.out_path[:-4], overwrite=False).assert_called_once()
        with open(self.out_path, "rb") as fh:
            self.assertEqual(fh.read(), b"old")
        self.plotter.screenshot.assert_not_called()


class TestFrameDuration(unittest.TestCase):
    """The duration is a multiple of 10 ms and the nearest one to the speed."""

    def test_duration(self):
        expected = {1: 1000, 5: 200, 15: 70, 30: 30, 34: 30, 50: 20}
        got = {fps: giffer_mod.frame_duration_ms(fps) for fps in expected}
        self.assertEqual(got, expected)

    def test_speed_box_stops_at_the_fastest_gif(self):
        dialog = giffer_mod.GifferDialog(MagicMock())
        dialog.fps_spin.setRange.assert_called_once_with(1, 50)


class TestGenerateGifOpaque(TestGenerateGifTransparentPillowPath):
    """With "Transparent Background" off the GIF is written with Pillow, because PyVista's
    open_gif() raises without the optional imageio package."""

    # Do not run the inherited tests a second time.
    test_transparent_hq_pillow_path_writes_real_gif = None
    test_transparent_no_hq_pillow_path_writes_real_gif = None
    test_anti_aliasing_enable_failure_is_logged_and_swallowed = None
    test_disable_anti_aliasing_failure_is_logged_and_swallowed = None

    def setUp(self):
        super().setUp()
        self.plotter.open_gif.side_effect = ModuleNotFoundError(
            "Install imageio to use `open_gif`"
        )
        self.dialog.transparency_check.isChecked.return_value = False
        self.colors = [(200, 0, 0), (0, 200, 0), (0, 0, 200)]
        frames = iter(self.colors)

        def _screenshot(transparent_background=None, return_img=None):
            self.assertIs(transparent_background, False)
            self.assertTrue(return_img)
            img = np.full((8, 8, 3), 255, np.uint8)  # white background
            img[2:6, 2:6] = next(frames)
            return img

        self.plotter.screenshot.side_effect = _screenshot

    def _generate(self, fps, use_hq):
        self.dialog.fps_spin.value.return_value = fps
        self.dialog.hq_check.isChecked.return_value = use_hq
        with patch("PySide6.QtWidgets.QFileDialog.getSaveFileName") as mock_get_save, \
                patch("PySide6.QtWidgets.QMessageBox.critical") as mock_critical:
            mock_get_save.return_value = (self.out_path, "GIF Files (*.gif)")
            self.dialog.generate_gif()
        mock_critical.assert_not_called()
        self.dialog.accept.assert_called_once()

    def _check_file(self, duration):
        from PIL import Image  # pylint: disable=import-outside-toplevel
        with Image.open(self.out_path) as gif:
            self.assertEqual(gif.n_frames, 3)
            self.assertEqual(gif.info["loop"], 0)
            for i, color in enumerate(self.colors):
                gif.seek(i)
                self.assertEqual(gif.info["duration"], duration)
                pixels = np.asarray(gif.convert("RGBA")).astype(int)
                np.testing.assert_allclose(pixels[0, 0], (255, 255, 255, 255), atol=2)
                np.testing.assert_allclose(pixels[4, 4], (*color, 255), atol=2)

    def test_opaque_gif_is_written_without_imageio(self):
        self._generate(fps=10, use_hq=True)
        self._check_file(duration=100)

    def test_opaque_gif_uses_the_speed_of_the_dialog(self):
        # 5 FPS is the default; open_gif() without fps always gave 10.
        self._generate(fps=5, use_hq=False)
        self._check_file(duration=200)

    def test_missing_pillow_is_reported_before_the_file_dialog(self):
        with patch.object(giffer_mod, "HAS_PIL", False), \
                patch("PySide6.QtWidgets.QFileDialog.getSaveFileName") as mock_get_save, \
                patch("PySide6.QtWidgets.QMessageBox.warning") as mock_warning:
            self.dialog.generate_gif()
        mock_warning.assert_called_once()
        self.assertIn("Pillow", mock_warning.call_args[0][2])
        mock_get_save.assert_not_called()


class TestGenerateGifExceptionBranch(unittest.TestCase):
    """Verify the top-level try/except reports errors via QMessageBox.critical
    (lines 279-281) without raising, and still restores camera state."""

    def setUp(self):
        self.context = MagicMock()
        self.dialog = giffer_mod.GifferDialog(self.context)
        self.dialog.axis_combo = MagicMock()
        self.dialog.angle_spin = MagicMock()
        self.dialog.frames_spin = MagicMock()
        self.dialog.fps_spin = MagicMock()
        self.dialog.transparency_check = MagicMock()
        self.dialog.hq_check = MagicMock()
        self.dialog.inverse_check = MagicMock()
        self.dialog.accept = MagicMock()

        self.context.current_molecule = MagicMock()
        mw = MagicMock()
        mw.init_manager.current_file_path = None
        self.context.get_main_window.return_value = mw

        self.dialog.axis_combo.currentIndex.return_value = 0
        self.dialog.angle_spin.value.return_value = 360
        self.dialog.frames_spin.value.return_value = 4
        self.dialog.fps_spin.value.return_value = 10
        self.dialog.inverse_check.isChecked.return_value = False
        self.dialog.transparency_check.isChecked.return_value = False
        self.dialog.hq_check.isChecked.return_value = False

        self.plotter = MagicMock()
        self.context.plotter = self.plotter
        self.plotter.camera_position = ((0, 0, 10), (0, 0, 0), (0, 1, 0))
        self.plotter.camera.position = (0, 0, 10)
        self.plotter.camera.up = (0, 1, 0)
        self.plotter.camera.focal_point = (0, 0, 0)

    @patch("PySide6.QtWidgets.QFileDialog.getSaveFileName")
    def test_screenshot_failure_shows_critical_and_restores_camera(self, mock_get_save):
        mock_get_save.return_value = ("broken.gif", "GIF Files (*.gif)")
        self.plotter.screenshot.side_effect = RuntimeError("no picture")

        with patch("PySide6.QtWidgets.QMessageBox.critical") as mock_critical:
            self.dialog.generate_gif()
            mock_critical.assert_called_once()

        # accept() must NOT be called on failure.
        self.dialog.accept.assert_not_called()
        # Camera restoration still happens in `finally`.
        self.assertEqual(self.plotter.camera_position, ((0, 0, 10), (0, 0, 0), (0, 1, 0)))
        self.plotter.render.assert_called()


class TestOrbitCameraAxisBranches(unittest.TestCase):
    """Cover the remaining axis-selection branches and degenerate-vector
    early returns in _orbit_camera (lines 329, 339-350, 355)."""

    def setUp(self):
        self.plotter = MagicMock()
        self.camera = MagicMock()
        self.plotter.camera = self.camera
        self.renderer = MagicMock()
        self.plotter.renderer = self.renderer
        self.dialog = giffer_mod.GifferDialog.__new__(giffer_mod.GifferDialog)

    def _run(self, axis_idx, pos=(0.0, -10.0, 0.0), up=(0.0, 0.0, 1.0), fp=(0.0, 0.0, 0.0)):
        self.camera.focal_point = fp
        self.camera.position = pos
        self.camera.up = up
        self.dialog._orbit_camera(
            self.plotter, axis_idx=axis_idx, step=30, frame_idx=1,
            initial_pos=pos, initial_up=up,
        )

    def test_x_axis_global(self):
        self._run(axis_idx=1)
        self.camera.SetPosition.assert_called_once()
        self.camera.SetViewUp.assert_called_once()

    def test_y_axis_global(self):
        self._run(axis_idx=2)
        self.camera.SetPosition.assert_called_once()
        self.camera.SetViewUp.assert_called_once()

    def test_roll_axis(self):
        self._run(axis_idx=3)
        self.camera.SetPosition.assert_called_once()
        self.camera.SetViewUp.assert_called_once()

    def test_elevation_axis(self):
        self._run(axis_idx=4)
        self.camera.SetPosition.assert_called_once()
        self.camera.SetViewUp.assert_called_once()

    def test_azimuth_axis(self):
        self._run(axis_idx=5)
        self.camera.SetPosition.assert_called_once()
        self.camera.SetViewUp.assert_called_once()

    def test_unknown_axis_returns_without_action(self):
        self._run(axis_idx=99)
        self.camera.SetPosition.assert_not_called()
        self.camera.SetViewUp.assert_not_called()
        self.renderer.ResetCameraClippingRange.assert_not_called()

    def test_degenerate_view_vector_returns_early(self):
        # pos == fp -> view_vec is zero -> view_norm < eps -> early return (line 329).
        self._run(axis_idx=0, pos=(0.0, 0.0, 0.0), fp=(0.0, 0.0, 0.0))
        self.camera.SetPosition.assert_not_called()
        self.camera.SetViewUp.assert_not_called()

    def test_degenerate_up_vector_returns_early(self):
        # up is zero -> up_norm < eps -> early return (line 329).
        self._run(axis_idx=0, up=(0.0, 0.0, 0.0))
        self.camera.SetPosition.assert_not_called()
        self.camera.SetViewUp.assert_not_called()

    def test_degenerate_rotation_axis_returns_early(self):
        # Elevation axis = cross(up_dir, view_dir). Make up parallel to view
        # so right_dir ~ 0 -> axis_norm < eps -> early return (line 355).
        self._run(axis_idx=4, pos=(0.0, 0.0, 10.0), up=(0.0, 0.0, 1.0), fp=(0.0, 0.0, 0.0))
        self.camera.SetPosition.assert_not_called()
        self.camera.SetViewUp.assert_not_called()


if __name__ == "__main__":
    unittest.main()
