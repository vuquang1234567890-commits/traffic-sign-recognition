import os
import sys

import numpy as np
import tensorflow as tf
from PIL import Image
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QPushButton,
    QLabel,
    QListWidget,
    QComboBox,
    QFileDialog,
    QVBoxLayout,
    QHBoxLayout,
    QScrollArea,
    QFrame,
)
from PySide6.QtGui import QPixmap
from PySide6.QtCore import Qt

IMG_WIDTH = 30
IMG_HEIGHT = 30
SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tiff", ".ppm")

SIGN_LABELS = {
    0: "Speed limit (20km/h)",
    1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)",
    3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)",
    5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)",
    7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5 metric tons",
    11: "Right-of-way at the next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 metric tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 metric tons",
    43: "Cấm xe đạp",
}

LABEL_OPTIONS = ["Tất cả"] + [SIGN_LABELS[i] for i in sorted(SIGN_LABELS)]


class ImageViewer(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Image Upload and Preview")
        self.resize(960, 640)
        self.setMinimumSize(780, 540)

        self.images = []
        self.image_items = []
        self.filtered_items = []
        self.current_folder = None
        self.current_pixmap = None
        self.model = None
        self.model_path = None

        self._build_ui()

        # Auto-load model if available
        self._auto_load_model()

    def _auto_load_model(self):
        model_file = "model.h5"
        if os.path.exists(model_file):
            try:
                self.model = tf.keras.models.load_model(model_file)
                self.model_path = model_file
                self.model_status_label.setText(f"Model: {model_file}")
            except Exception as exc:
                self.model = None
                self.model_path = None
                self.model_status_label.setText("Model: none")
                print(f"Failed to auto-load model: {exc}")
        else:
            self.model_status_label.setText("Model: none")

    def _build_ui(self):
        main_layout = QVBoxLayout(self)

        button_layout = QHBoxLayout()

        load_folder_button = QPushButton("Load Folder")
        load_folder_button.clicked.connect(self.load_folder)
        button_layout.addWidget(load_folder_button)

        upload_button = QPushButton("Upload Images")
        upload_button.clicked.connect(self.upload_images)
        button_layout.addWidget(upload_button)

        load_model_button = QPushButton("Load Model")
        load_model_button.clicked.connect(self.load_model)
        button_layout.addWidget(load_model_button)

        self.filter_combo = QComboBox()
        self.filter_combo.addItems(LABEL_OPTIONS)
        self.filter_combo.currentIndexChanged.connect(self.apply_filter)
        self.filter_combo.setFixedWidth(260)
        button_layout.addWidget(self.filter_combo)

        self.status_label = QLabel("No images loaded.")
        button_layout.addWidget(self.status_label)
        button_layout.addStretch()

        self.model_status_label = QLabel("Model: none")
        self.model_status_label.setStyleSheet("color: #555; margin-left: 12px;")
        button_layout.addWidget(self.model_status_label)

        main_layout.addLayout(button_layout)

        self.folder_label = QLabel("Folder: none")
        self.folder_label.setStyleSheet("color: #555; margin-bottom: 8px;")
        main_layout.addWidget(self.folder_label)

        content_layout = QHBoxLayout()

        self.list_widget = QListWidget()
        self.list_widget.setFixedWidth(320)
        self.list_widget.itemSelectionChanged.connect(self.on_select)
        content_layout.addWidget(self.list_widget)

        preview_panel = QWidget()
        preview_layout = QVBoxLayout(preview_panel)

        self.image_label = QLabel("Select an image file to preview.")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setFrameShape(QFrame.StyledPanel)
        self.image_label.setStyleSheet("background-color: #f8f8f8; padding: 16px;")
        self.image_label.setMinimumSize(420, 320)
        preview_layout.addWidget(self.image_label, stretch=3)

        self.sign_label = QLabel("Đây là biển báo: Chưa xác định.")
        self.sign_label.setAlignment(Qt.AlignCenter)
        self.sign_label.setStyleSheet("color: #222; margin-top: 10px; font-weight: bold;")
        preview_layout.addWidget(self.sign_label)

        self.details_label = QLabel("Chọn một ảnh để xem chi tiết...")
        self.details_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.details_label.setWordWrap(True)
        self.details_label.setStyleSheet("color: #333; margin-top: 10px;")
        preview_layout.addWidget(self.details_label, stretch=1)

        preview_area = QScrollArea()
        preview_area.setWidgetResizable(True)
        preview_area.setWidget(preview_panel)
        content_layout.addWidget(preview_area, stretch=1)

        main_layout.addLayout(content_layout)

    def load_model(self):
        model_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Keras model file",
            os.path.expanduser("~"),
            "Keras Model (*.h5);;All files (*)",
        )
        if not model_path:
            return

        try:
            self.model = tf.keras.models.load_model(model_path)
            self.model_path = model_path
            self.model_status_label.setText(f"Model: {os.path.basename(model_path)}")
            self._set_status("Model loaded successfully.")
        except Exception as exc:
            self.model = None
            self.model_path = None
            self.model_status_label.setText("Model: none")
            self._set_status(f"Failed to load model: {exc}")

    def load_folder(self):
        folder_path = QFileDialog.getExistingDirectory(
            self,
            "Select folder containing images",
            os.path.expanduser("~"),
        )
        if not folder_path:
            return

        image_paths = self._scan_folder(folder_path)
        if not image_paths:
            self._set_status("No supported image files were found in the selected folder.")
            return

        self._set_image_items(image_paths)
        self.current_folder = folder_path
        self.folder_label.setText(f"Folder: {folder_path}")
        self._set_status(f"Loaded {len(self.image_items)} image(s) from folder.")

    def upload_images(self):
        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select image files",
            os.path.expanduser("~"),
            "Image files (*.png *.jpg *.jpeg *.bmp *.gif *.tiff *.ppm);;All files (*)",
        )

        if not file_paths:
            return

        valid_paths = [path for path in file_paths if self._is_image_file(path)]
        if not valid_paths:
            self._set_status("No supported image files were selected.")
            return

        self._set_image_items(valid_paths)
        self.current_folder = None
        self.folder_label.setText("Folder: none")
        self._set_status(f"Loaded {len(self.image_items)} image(s). Select one to preview.")

    def apply_filter(self):
        selected_label = self.filter_combo.currentText()
        if selected_label == "Tất cả":
            self.filtered_items = list(self.image_items)
        else:
            self.filtered_items = [item for item in self.image_items if item["label"] == selected_label]

        self._reload_list()

    def _set_image_items(self, image_paths):
        self.images = image_paths
        self.image_items = [
            {
                "path": path,
                "label": self._identify_sign(path) or "Không xác định",
            }
            for path in self.images
        ]
        self.filter_combo.setCurrentIndex(0)
        self.filtered_items = list(self.image_items)
        self._reload_list()
        self.image_label.setText("Choose a file from the list to preview.")
        self.image_label.setPixmap(QPixmap())
        self.sign_label.setText("Đây là biển báo: Chưa xác định.")
        self.details_label.setText("Chọn một ảnh để xem chi tiết...")

    def _reload_list(self):
        self.list_widget.clear()
        for item in self.filtered_items:
            self.list_widget.addItem(f"{os.path.basename(item['path'])} — {item['label']}")
        if not self.filtered_items:
            self._set_status("No images match the selected filter.")

    def _scan_folder(self, folder_path):
        image_paths = []
        for root, _, files in os.walk(folder_path):
            for file_name in files:
                file_path = os.path.join(root, file_name)
                if self._is_image_file(file_path):
                    image_paths.append(file_path)
        return sorted(image_paths)

    def _is_image_file(self, path):
        return os.path.splitext(path)[1].lower() in SUPPORTED_EXTENSIONS

    def on_select(self):
        selected_items = self.list_widget.selectedItems()
        if not selected_items:
            return

        index = self.list_widget.row(selected_items[0])
        self._show_image(self.filtered_items[index]["path"])

    def _show_image(self, path):
        pixmap = QPixmap(path)
        if pixmap.isNull():
            self._set_status("Unable to open image.")
            self.image_label.setText("Could not open image.")
            self.sign_label.setText("Đây là biển báo: Không xác định.")
            self.details_label.setText("Không thể mở file này.")
            return

        self.current_pixmap = pixmap
        self._update_preview()
        self._set_sign_label_from_path(path)
        self._set_details(path)

    def _update_preview(self):
        if self.current_pixmap is None:
            return

        available_size = self.image_label.size()
        scaled = self.current_pixmap.scaled(
            available_size,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.image_label.setPixmap(scaled)
        self.image_label.setText("")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_preview()

    def _set_details(self, path):
        file_label = self._identify_sign(path) or "Không xác định"
        predicted_label = "N/A"
        confidence = None
        model_source = "No model loaded"

        if self.model is not None:
            predicted_label, confidence = self._predict_with_model(path)
            model_source = os.path.basename(self.model_path) if self.model_path else "Loaded model"

        image = Image.open(path)
        width, height = image.size

        details = [
            f"Tên file: {os.path.basename(path)}",
            f"Đường dẫn: {path}",
            f"Kích thước ảnh: {width} x {height}",
            f"Nhãn theo file/folder: {file_label}",
            f"Model: {model_source}",
        ]

        if self.model is not None:
            confidence_text = f" ({confidence * 100:.1f}% độ tin cậy)" if confidence is not None else ""
            details.append(f"Dự đoán model: {predicted_label}{confidence_text}")

        self.details_label.setText("\n".join(details))

    def _predict_with_model(self, path):
        image = Image.open(path).convert("RGB")
        image = image.resize((IMG_WIDTH, IMG_HEIGHT), Image.LANCZOS)
        array = np.asarray(image, dtype=np.float32) / 255.0
        array = np.expand_dims(array, axis=0)

        predictions = self.model.predict(array, verbose=0)
        probabilities = np.asarray(predictions).reshape(-1)
        label_index = int(np.argmax(probabilities))
        confidence = float(np.max(probabilities))
        label_text = SIGN_LABELS.get(label_index, "Không xác định")
        return label_text, confidence

    def _identify_sign(self, path):
        code = self._extract_sign_code_from_path(path)
        if code is not None and code in SIGN_LABELS:
            return SIGN_LABELS[code]
        return None

    def _extract_sign_code_from_path(self, path):
        parts = os.path.normpath(path).split(os.path.sep)
        for part in reversed(parts):
            if part.isdigit():
                return int(part)

        basename = os.path.splitext(os.path.basename(path))[0]
        prefix = basename.split("_")[0]
        if prefix.isdigit():
            return int(prefix)

        return None

    def _set_sign_label_from_path(self, path):
        sign_text = self._identify_sign(path)
        if sign_text:
            self.sign_label.setText(f"Đây là biển báo: {sign_text}")
        else:
            self.sign_label.setText("Đây là biển báo: Không xác định.")

    def _set_status(self, text):
        self.status_label.setText(text)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    viewer = ImageViewer()
    viewer.show()
    sys.exit(app.exec())
