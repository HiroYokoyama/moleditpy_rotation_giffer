"""
Rotation Giffer Plugin for MoleditPy.
Allows generating rotating GIF animations around global or view axes by orbiting the camera.

Source code, README, and full license (GNU GPL):
    https://github.com/HiroYokoyama/moleditpy_rotation_giffer
Copyright (c) HiroYokoyama. Licensed under the GNU Lesser General Public License;
see the LICENSE file in the repository above for the full terms.
"""

# pylint: disable=too-many-instance-attributes,too-many-locals,too-many-branches
# pylint: disable=too-many-statements,too-many-arguments,too-many-positional-arguments
# pylint: disable=no-name-in-module

import os
import math
import logging
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout,
                             QComboBox, QSpinBox, QCheckBox, QPushButton,
                             QFileDialog, QMessageBox, QFormLayout)
import numpy as np

# Set up logging for the plugin
logger = logging.getLogger(__name__)

# Pillow writes the GIF files. PyVista depends on it, so it is normally there.
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

# --- Plugin Metadata ---
PLUGIN_NAME = "Rotation Giffer"
PLUGIN_VERSION = "2.0.2"
PLUGIN_AUTHOR = "HiroYokoyama"
PLUGIN_DESCRIPTION = "Creates a rotating GIF around global or view axes by orbiting the camera."
PLUGIN_CATEGORY = "Export"
PLUGIN_SUPPORTED_MOLEDITPY_VERSION = ">=5.0.0, <6.0.0"

# A GIF counts in 1/100 s, and viewers commonly slow down frames shorter than 2/100 s.
MAX_FPS = 50


def initialize(context):
    """
    Register the tool in the Export menu.
    """
    context.add_export_action("Generate Rotation GIF...", lambda: show_giffer_dialog(context))


def show_giffer_dialog(context):
    """
    Singleton Pattern: Check if the window is already active, otherwise create it.
    """
    win = context.get_window("rotation_giffer_dialog")
    if win:
        win.show()
        win.raise_()
        return

    mw = context.get_main_window()
    dialog = GifferDialog(context, mw)
    # Safely register the window to prevent garbage collection
    context.register_window("rotation_giffer_dialog", dialog)
    dialog.show()


def frame_duration_ms(fps):
    """Frame duration nearest to the speed in whole 1/100 s, the unit of a GIF."""
    return max(2, round(100 / fps)) * 10


def read_anti_aliasing(plotter):
    """Anti-aliasing state of the view, for restore_anti_aliasing()."""
    renderer = plotter.renderer
    # PyVista has no public question for an active SSAA pass.
    passes = getattr(renderer, "_render_passes", None)
    return {
        "samples": plotter.render_window.GetMultiSamples(),
        "ssaa": getattr(passes, "_ssaa_pass", None) is not None,
        "fxaa": bool(renderer.GetUseFXAA()),
    }


def restore_anti_aliasing(plotter, state):
    """Put back what enable_anti_aliasing('ssaa') changed."""
    if not state["ssaa"]:
        plotter.disable_anti_aliasing()
        plotter.renderer.SetUseFXAA(state["fxaa"])
    plotter.render_window.SetMultiSamples(state["samples"])


class GifferDialog(QDialog):
    """
    Dialog window for specifying GIF generation settings and executing the generation.
    """
    def __init__(self, context, parent=None):
        super().__init__(parent)
        self.context = context
        self.setWindowTitle("Rotation Giffer")
        self._running = False
        self._cancelled = False
        self.setup_ui()

    def setup_ui(self):
        """
        Setup the layout and input widgets for the dialog.
        """
        layout = QVBoxLayout(self)
        form = QFormLayout()

        # Axis Selection (Absolute Global Axes + Local View Axes)
        self.axis_combo = QComboBox()
        self.axis_combo.addItems([
            "Z Axis (Global)",
            "X Axis (Global)",
            "Y Axis (Global)",
            "Roll (Spin around line of sight)",
            "Elevation (Pitch up/down)",
            "Azimuth (Yaw left/right)"
        ])
        form.addRow("Rotation Axis:", self.axis_combo)

        # --- Inverse Rotation Checkbox ---
        self.inverse_check = QCheckBox("Inverse Rotation (Reverse Direction)")
        self.inverse_check.setChecked(False)
        form.addRow("Direction:", self.inverse_check)

        # Total Rotation Angle
        self.angle_spin = QSpinBox()
        self.angle_spin.setRange(10, 3600)
        self.angle_spin.setValue(360)
        self.angle_spin.setSuffix(" °")
        form.addRow("Total Rotation:", self.angle_spin)

        # Frames (Controls smoothness)
        self.frames_spin = QSpinBox()
        self.frames_spin.setRange(5, 360)
        self.frames_spin.setValue(36)
        form.addRow("Total Frames:", self.frames_spin)

        # Speed Control (FPS)
        self.fps_spin = QSpinBox()
        self.fps_spin.setRange(1, MAX_FPS)
        self.fps_spin.setValue(5)
        self.fps_spin.setSuffix(" FPS")
        self.fps_spin.setToolTip(
            "A GIF counts in 1/100 s, so the speed is rounded to the nearest one possible."
        )
        form.addRow("Speed:", self.fps_spin)

        # Transparent Background Checkbox
        self.transparency_check = QCheckBox("Transparent Background")
        self.transparency_check.setChecked(True)

        # High Quality Colors & Rendering Checkbox
        self.hq_check = QCheckBox("High Quality Colors & Anti-Aliasing")
        self.hq_check.setChecked(True)

        # Disable advanced options if PIL is missing in the environment
        if not HAS_PIL:
            self.transparency_check.setEnabled(False)
            self.transparency_check.setChecked(False)
            self.hq_check.setEnabled(False)
            self.transparency_check.setToolTip(
                "PIL (Pillow) library is required to export GIFs."
            )

        form.addRow("Options:", self.transparency_check)
        form.addRow("", self.hq_check)

        layout.addLayout(form)

        # Action Buttons
        btn_layout = QHBoxLayout()
        self.btn_generate = QPushButton("Generate GIF")
        self.btn_cancel = QPushButton("Cancel")
        self.btn_generate.clicked.connect(self.generate_gif)
        self.btn_cancel.clicked.connect(self.reject)

        btn_layout.addWidget(self.btn_generate)
        btn_layout.addWidget(self.btn_cancel)
        layout.addLayout(btn_layout)

    def reject(self):
        """Cancel or close: during a run, stop it first and close afterwards."""
        if self._running:
            self._cancelled = True
            return
        super().reject()

    def _set_running(self, running):
        """Lock every control except Cancel while the GIF is made."""
        self._running = running
        for widget in (
            self.axis_combo,
            self.inverse_check,
            self.angle_spin,
            self.frames_spin,
            self.fps_spin,
            self.btn_generate,
        ):
            widget.setEnabled(not running)
        for widget in (self.transparency_check, self.hq_check):
            widget.setEnabled(HAS_PIL and not running)

    def _confirm_overwrite(self, path):
        """Ask before replacing a file that the save dialog did not ask about."""
        answer = QMessageBox.question(
            self,
            "Rotation Giffer",
            f"{os.path.basename(path)} already exists.\nDo you want to replace it?",
        )
        return answer == QMessageBox.StandardButton.Yes

    def generate_gif(self):
        """
        Gathers settings, performs the orbital camera math frame-by-frame,
        captures screenshots, saves the GIF file, and restores the original camera.
        """
        if self._running:
            return

        # Validate that a molecule is present
        if not self.context.current_molecule:
            QMessageBox.warning(self, "Warning", "No molecule loaded.")
            return

        if not HAS_PIL:
            QMessageBox.warning(
                self, "Warning", "The Pillow library is required to export GIFs."
            )
            return

        # Retrieve axis selection first to build the suffix
        axis_idx = self.axis_combo.currentIndex()
        suffix_map = {
            0: "_ZRot",
            1: "_XRot",
            2: "_YRot",
            3: "_RollRot",
            4: "_ElevRot",
            5: "_AzimRot"
        }
        suffix = suffix_map.get(axis_idx, "_Rot")

        # Determine default save path based on current loaded file
        mw = self.context.get_main_window()
        default_path = ""
        if (
            mw
            and hasattr(mw, "init_manager")
            and getattr(mw.init_manager, "current_file_path", None)
        ):
            base_path = mw.init_manager.current_file_path
            if base_path:
                dir_name = os.path.dirname(base_path)
                base_name, _ = os.path.splitext(os.path.basename(base_path))
                default_path = os.path.normpath(
                    os.path.join(dir_name, f"{base_name}{suffix}.gif")
                )

        if not default_path:
            default_path = f"molecule{suffix}.gif"

        save_path, _ = QFileDialog.getSaveFileName(
            self, "Save Rotating GIF", default_path, "GIF Files (*.gif)"
        )
        if not save_path:
            return
        # Not every save dialog adds the extension, and Pillow needs it
        if not save_path.lower().endswith(".gif"):
            save_path += ".gif"
            if os.path.exists(save_path) and not self._confirm_overwrite(save_path):
                return

        # Retrieve remaining user inputs
        total_angle = self.angle_spin.value()
        frames = self.frames_spin.value()
        fps = self.fps_spin.value()
        use_transparency = self.transparency_check.isChecked()
        use_hq = self.hq_check.isChecked()

        # --- Retrieve inverse selection ---
        use_inverse = self.inverse_check.isChecked()

        # Calculate duration per frame in milliseconds
        frame_duration = frame_duration_ms(fps)

        # Direct access to the PyVista plotter
        plotter = self.context.plotter

        # ---  Apply the inversion to the step calculation ---
        direction_multiplier = -1 if use_inverse else 1
        step = (total_angle / frames) * direction_multiplier

        # Save exact initial camera state so it can be restored perfectly later
        initial_cpos = plotter.camera_position        # Full 3x3 state for restoring later
        initial_pos_coord = plotter.camera.position   # Just the (X, Y, Z) for the math
        initial_cam_up = plotter.camera.up

        aa_state = None
        self._cancelled = False
        self._set_running(True)
        try:
            self.context.show_status_message("Generating GIF... Please wait.", 10000)

            if use_hq:
                try:
                    aa_state = read_anti_aliasing(plotter)
                    plotter.enable_anti_aliasing('ssaa')
                except Exception as aa_err:  # pylint: disable=broad-exception-caught
                    logger.warning("Failed to enable anti-aliasing: %s", aa_err)

            # Pillow writes both kinds of GIF: PyVista's open_gif() needs the
            # optional imageio package, which MoleditPy does not install.
            images = []
            for i in range(frames):
                # Always pass the choice: PyVista remembers the last one.
                img_array = plotter.screenshot(
                    transparent_background=use_transparency, return_img=True
                )
                img = Image.fromarray(img_array)

                if not use_transparency:
                    # No color is needed for transparency, so use all 256
                    img_rgb = img.convert('RGB')
                    images.append(
                        img_rgb.convert('P', palette=Image.Palette.ADAPTIVE, colors=256)
                    )
                elif use_hq:
                    alpha = img.getchannel('A')
                    img_rgb = img.convert('RGB')
                    img_p = img_rgb.convert('P', palette=Image.Palette.ADAPTIVE, colors=255)
                    mask = Image.eval(alpha, lambda a: 255 if a <= 128 else 0)
                    img_p.paste(255, mask)
                    img_p.info['transparency'] = 255
                    images.append(img_p)
                else:
                    images.append(img)

                # Rotate the CAMERA, not the molecule
                self._orbit_camera(
                    plotter, axis_idx, step, i + 1, initial_pos_coord, initial_cam_up
                )
                if self._cancelled:
                    break

            if self._cancelled:
                self.context.show_status_message("GIF generation cancelled.", 5000)
                return

            images[0].save(
                save_path,
                save_all=True,
                append_images=images[1:],
                duration=frame_duration,
                loop=0,
                # Clear the previous frame only where it would show through
                disposal=2 if use_transparency else 1
            )

            self.context.show_status_message(f"GIF saved to: {save_path}", 5000)
            self.accept()

        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.exception("Failed to generate GIF")
            QMessageBox.critical(self, "Error", f"Failed to generate GIF:\n{e}")
        finally:
            if aa_state is not None:
                try:
                    if getattr(plotter, 'render_window', None) is not None:
                        restore_anti_aliasing(plotter, aa_state)
                except Exception as aa_err:  # pylint: disable=broad-exception-caught
                    logger.warning("Failed to restore anti-aliasing: %s", aa_err)

            # Restore the camera state cleanly (including up-vector for view rotations)
            plotter.camera_position = initial_cpos
            plotter.camera.up = initial_cam_up
            # Only re-render the existing scene; a full draw_molecule_3d() rebuild
            # is unnecessary here and would wipe any transient viewer state.
            plotter.renderer.ResetCameraClippingRange()
            plotter.render()
            self._set_running(False)
            if self._cancelled:
                self.reject()

    def _orbit_camera(
        self,
        plotter,
        axis_idx,
        step,
        frame_idx=1,
        initial_pos=None,
        initial_up=None,
    ):
        """
        Orbits the camera by 'step * frame_idx' degrees around the selected axis index
        relative to initial_pos/initial_up, updating VTK positions directly.
        """
        cam = plotter.camera

        # Ensure all coordinates are explicitly converted to NumPy arrays
        # This handles the tuple vs float/array mismatch
        fp = np.array(cam.focal_point, dtype=float)

        # Use initial_pos if provided, otherwise current cam.position
        pos = np.array(initial_pos if initial_pos is not None else cam.position, dtype=float)
        up = np.array(initial_up if initial_up is not None else cam.up, dtype=float)

        # Now vector subtraction is valid because both sides are NumPy arrays
        view_vec = pos - fp

        # Prevent division by zero
        eps = 1e-8
        view_norm = np.linalg.norm(view_vec)
        up_norm = np.linalg.norm(up)
        if view_norm < eps or up_norm < eps:
            return

        # Calculate local axes (camera-based)
        view_dir = view_vec / view_norm
        up_dir = up / up_norm
        right_dir = np.cross(up_dir, view_dir)

        # Determine the axis of rotation
        if axis_idx == 0:   # Z Axis (Global)
            axis = np.array([0.0, 0.0, 1.0])
        elif axis_idx == 1: # X Axis (Global)
            axis = np.array([1.0, 0.0, 0.0])
        elif axis_idx == 2: # Y Axis (Global)
            axis = np.array([0.0, 1.0, 0.0])
        elif axis_idx == 3: # Roll (Spin) -> line of sight
            axis = view_dir
        elif axis_idx == 4: # Elevation (Pitch) -> right vector
            axis = right_dir
        elif axis_idx == 5: # Azimuth (Yaw) -> up vector
            axis = up_dir
        else:
            return

        # Normalize the rotation axis
        axis_norm = np.linalg.norm(axis)
        if axis_norm < eps:
            return
        axis = axis / axis_norm

        # Calculate absolute rotation angle in radians
        theta = math.radians(-step * frame_idx)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        # Rodrigues' rotation formula
        # Rotates vector 'v' around axis 'k' by 'theta'
        def rotate_vec(v, k):
            return (
                v * cos_t
                + np.cross(k, v) * sin_t
                + k * np.dot(k, v) * (1 - cos_t)
            )

        # Rotate both the view vector and the up vector simultaneously
        # (This ensures the 90-degree orthogonal relationship is maintained)
        new_view_vec = rotate_vec(view_vec, axis)
        new_up = rotate_vec(up, axis)

        # Update via VTK native setters to bypass PyVista's internal auto-reset triggers
        cam.SetPosition(*(fp + new_view_vec))
        cam.SetViewUp(*new_up)

        # Manually reset clipping range before rendering
        plotter.renderer.ResetCameraClippingRange()
        plotter.render()

        # Process paint events to allow macOS Cocoa backbuffer to update/swap buffers
        QCoreApplication.processEvents()
