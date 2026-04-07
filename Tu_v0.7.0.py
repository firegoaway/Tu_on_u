import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
import io
import sys
import math
import os

# Добавляем текущую директорию в путь поиска модулей
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# Путь к встроенному Pandoc
pandoc_embed_dir = os.path.join(current_dir, 'pandoc_embed')
pandoc_exe = os.path.join(pandoc_embed_dir, 'pandoc.exe')

# Добавляем pandoc_embed в PATH для поиска pandoc.exe
if os.path.isdir(pandoc_embed_dir):
    os.environ['PATH'] = pandoc_embed_dir + os.pathsep + os.environ.get('PATH', '')

from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, QVBoxLayout, QHBoxLayout,
                             QLineEdit, QPushButton, QComboBox, QMessageBox, QFileDialog, QStatusBar,
                             QFormLayout, QTabWidget)
from PyQt6.QtGui import QPalette, QColor, QFont, QPixmap, QDoubleValidator, QIntValidator, QIcon
from PyQt6.QtCore import Qt, QLocale, QSize

# Ensure Matplotlib uses a non-GUI backend
plt.switch_backend('Agg')

# ============================================================================
# БАЗОВЫЙ КЛАСС – общие элементы UI, константы, методы расчёта
# ============================================================================
class BaseCalcTab(QWidget):
    """Базовый класс для обеих вкладок: общие поля, стили, константы, методы."""

    # Физические константы
    sigma = 5.670374419e-8  # Постоянная Стефана-Больцмана, Вт/(м²·К⁴)
    g = 9.81                 # Ускорение свободного падения, м/с²
    rho = 1.2                # Плотность воздуха, кг/м³
    cp = 1.005               # Удельная теплоёмкость воздуха, кДж/(кг·K)

    def __init__(self):
        super().__init__()
        self._init_variables()
        self._setup_palette()

    def _init_variables(self):
        """Инициализация всех instance-переменных."""
        # Результаты расчёта
        self.temperatures_gas = []
        self.critical_time_gas = None
        self.Tu_solution = []
        self.x_mark_dTu = None
        self.y_mark_dTu = None
        self.time = None
        self.plot_pixmap = None

        # Динамически назначаемые callable-атрибуты
        self.q_func = None
        self.phi_func = None
        self.beta_val = None
        self.Delta_func = None

        # Флаги состояния
        self.has_results = False

        # Кнопки (создаются в подклассах, управляются главным окном)
        self.save_plot_button = None
        self.export_report_button = None
        self.export_report_docx_button = None

    # -----------------------------------------------------------------------
    # Стили
    # -----------------------------------------------------------------------
    def _setup_palette(self):
        palette = QPalette()
        palette.setColor(QPalette.ColorRole.Window, QColor(248, 250, 252))
        palette.setColor(QPalette.ColorRole.WindowText, QColor(30, 41, 59))
        palette.setColor(QPalette.ColorRole.Base, QColor(255, 255, 255))
        palette.setColor(QPalette.ColorRole.AlternateBase, QColor(241, 245, 249))
        palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(255, 255, 255))
        palette.setColor(QPalette.ColorRole.ToolTipText, QColor(30, 41, 59))
        palette.setColor(QPalette.ColorRole.Text, QColor(30, 41, 59))
        palette.setColor(QPalette.ColorRole.Button, QColor(186, 230, 253))
        palette.setColor(QPalette.ColorRole.ButtonText, QColor(3, 105, 161))
        palette.setColor(QPalette.ColorRole.Highlight, QColor(125, 211, 252))
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor(30, 41, 59))
        self.setPalette(palette)

    def _get_input_style(self):
        return """
            QLineEdit {
                padding: 8px;
                border: 1px solid #cbd5e1;
                border-radius: 5px;
                background-color: white;
                font-size: 14px;
            }
            QLineEdit:focus {
                border: 2px solid #7dd3fc;
            }
        """

    def _get_button_style(self):
        return """
            QPushButton {
                background-color: #bae6fd;
                color: #0369a1;
                border: none;
                border-radius: 5px;
                padding: 10px 15px;
                font-weight: bold;
                font-size: 14px;
                min-width: 120px;
            }
            QPushButton:hover {
                background-color: #7dd3fc;
            }
            QPushButton:pressed {
                background-color: #0284c7;
                color: white;
            }
            QPushButton:disabled {
                background-color: #e2e8f0;
                color: #94a3b8;
            }
        """

    # -----------------------------------------------------------------------
    # Хелперы создания полей ввода/вывода
    # -----------------------------------------------------------------------
    def _create_input_field(self, layout, name, label_text, default_value, tooltip_text, is_float=True):
        label = QLabel(label_text + ":")
        label.setFont(QFont("Segoe UI", 12))
        setattr(self, f"{name}_label", label)

        line_edit = QLineEdit(str(default_value))
        line_edit.setToolTip(tooltip_text)
        line_edit.setStyleSheet(self._get_input_style())
        if is_float:
            validator = QDoubleValidator()
            validator.setLocale(QLocale(QLocale.Language.English, QLocale.Country.UnitedStates))
            line_edit.setValidator(validator)
        else:
            validator = QIntValidator()
            line_edit.setValidator(validator)
        setattr(self, name, line_edit)
        layout.addRow(label, line_edit)

    def _create_output_field(self, layout, name, label_text, tooltip_text):
        label = QLabel(label_text + ":")
        label.setFont(QFont("Segoe UI", 12))

        line_edit = QLineEdit()
        line_edit.setReadOnly(True)
        line_edit.setToolTip(tooltip_text)
        line_edit.setStyleSheet(self._get_input_style())
        setattr(self, name, line_edit)
        layout.addRow(label, line_edit)

    # -----------------------------------------------------------------------
    # Абстрактные методы (переопределяются в подклассах)
    # -----------------------------------------------------------------------
    def _setup_ui(self):
        raise NotImplementedError("Подкласс должен реализовать _setup_ui()")

    def sprinkler_sensor_temp(self, Tu, t, T_func):
        """Функция правой части ОДУ для dTu/dt. Переопределяется в подклассах."""
        raise NotImplementedError("Подкласс должен реализовать sprinkler_sensor_temp()")

    def _generate_report_content(self, plot_filename):
        """Генерация содержимого отчёта. Переопределяется в подклассах."""
        raise NotImplementedError("Подкласс должен реализовать _generate_report_content()")

    def _get_xlabel(self):
        """Возвращает подпись оси X для графика. Переопределяется в подклассах."""
        tneh_f1 = "N/A"
        tneh_f2_f5 = "N/A"
        if self.critical_time_gas is not None and self.x_mark_dTu is not None:
            tneh_f1 = f"{self.critical_time_gas:.2f} + ({self.x_mark_dTu:.2f} - {self.critical_time_gas:.2f}) + 0 + 60 = {self.critical_time_gas + (self.x_mark_dTu - self.critical_time_gas) + 60:.2f}"
            tneh_f2_f5 = f"{self.critical_time_gas:.2f} + ({self.x_mark_dTu:.2f} - {self.critical_time_gas:.2f}) + 0 + 30 = {self.critical_time_gas + (self.x_mark_dTu - self.critical_time_gas) + 30:.2f}"
        return f'Время (с)\nДля Ф1: tн.э. = {tneh_f1}\nДля Ф2-Ф5: tн.э. = {tneh_f2_f5}'

    def _add_plot_annotations(self, ax1, ax2):
        """Добавить специфичные для вкладки аннотации на график. Переопределяется."""
        pass

    # -----------------------------------------------------------------------
    # Общие методы расчёта (используются обеими вкладками)
    # -----------------------------------------------------------------------
    def Psi(self, t):
        """Тепловая мощность пожара q(t)"""
        if self.q_func is None:
            raise ValueError("Ошибка: Функция q_func не инициализирована.")
        return self.q_func(t)

    def heat_release_rate(self, t):
        """
        Q(t) = Ψ(t) × 1000 × n
        n = 0.93 – коэффициент полноты сгорания (кг/кг)
        Ψ(t) в МДж/с → ×1000 → кВт
        """
        return self.Psi(t) * 1000 * 0.93

    def temperature_rise(self, Q):
        """
        Корреляция Томаса-Хинкли для температуры под потолком:
        ΔT = 16.9 · Q^(2/3) / H^(5/3)
        Q – в кВт, hu – в м, результат – в °C.
        """
        return 16.9 * Q**(2/3) / self.hu**(5/3)

    def u_dynamic(self, T):
        """
        Архимедова скорость восходящего потока:
        u = √(2·g·h·ΔT/T_amb)
        T – в °C, переводится в Кельвины внутри.
        """
        T_K = T + 273.15
        T_amb_K = self.Tu_0 + 273.15
        delta_T = T_K - T_amb_K
        if delta_T <= 0:
            return 0.0
        return np.sqrt(2 * self.g * self.hu * delta_T / T_amb_K)

    def gas_temperature(self, t):
        """
        Температура газовой среды под потолком.
        Использует корреляцию Томаса-Хинкли: ΔT = 16.9 · Q^(2/3) / hᵤ^(5/3)
        Q(t) – тепловая мощность пожара в кВт.
        Результат в °C.
        """
        Q = self.heat_release_rate(t)
        T = self.Tu_0 + self.temperature_rise(Q)
        return max(T, self.Tu_0)

    # -----------------------------------------------------------------------
    # Генерация графика (общая для обеих вкладок)
    # -----------------------------------------------------------------------
    def _create_plot_figure(self):
        """Создать и вернуть объект figure с графиком."""
        if self.time is None or len(self.time) == 0:
            return None

        # Определяем время отсечки
        max_plot_time = max(self.critical_time_gas or 0, self.x_mark_dTu or 0)
        if max_plot_time == 0:
            max_plot_time = self.tmax

        buffer_time = max(10, max_plot_time * 0.1)
        cut_time = max_plot_time + buffer_time

        cut_index = np.searchsorted(self.time, cut_time)
        if cut_index == 0:
            cut_index = 1
        if cut_index > len(self.time):
            cut_index = len(self.time)

        time_cut = self.time[:cut_index]
        temperatures_gas_cut = self.temperatures_gas[:cut_index]
        Tu_solution_cut = self.Tu_solution[:cut_index]

        fig, ax1 = plt.subplots(figsize=(10, 6))

        # Tᵤ на левой оси
        ax1.set_ylabel('Температура чувствительного элемента (Tᵤ) [°C]', color='black')
        ax1.plot(time_cut, Tu_solution_cut[:, 0], label="Tᵤ", color='black', linewidth=3, linestyle='-')
        if self.x_mark_dTu is not None and self.y_mark_dTu is not None:
            ax1.scatter(self.x_mark_dTu, self.y_mark_dTu, color='blue', marker='o', s=150, zorder=5,
                       label=f"Tᵤ = {self.Tu_i} °C\ntобн_инерц = {self.x_mark_dTu:.2f} сек")
            ax1.axhline(y=self.Tu_i, color='blue', linestyle='--', lw=1,
                       label=f'Критическая темп. Tᵤ = {self.Tu_i:.2f} °C', alpha=0.7)
        ax1.tick_params(axis='y', labelcolor='black')
        ax1.tick_params(axis='x', colors='black')

        # T_gas на правой оси
        ax2 = ax1.twinx()
        ax2.set_ylabel('Температура газов (T) [°C]', color='red')
        ax2.plot(time_cut, temperatures_gas_cut, color='red', label="Температура газов")
        if self.critical_time_gas is not None:
            ax2.scatter(self.critical_time_gas, self.Tu_i, color='red', marker='x', s=150, zorder=5,
                       label=f"T = {self.Tu_i} °C\ntпор = {self.critical_time_gas:.2f} сек")
            ax2.axhline(y=self.Tu_i, color='red', linestyle=':', lw=1,
                       label=f'Пороговая темп. T = {self.Tu_i:.2f} °C', alpha=0.7)
        ax2.tick_params(axis='y', labelcolor='red')

        # Подпись оси X
        ax1.set_xlabel(self._get_xlabel(), color='black')

        # Рамки осей
        for spine in ax1.spines.values():
            spine.set_edgecolor('black')
        for spine in ax2.spines.values():
            spine.set_edgecolor('black')

        # Заголовок
        fig.suptitle("График прогрева термочувствительного элемента до порога срабатывания (Tᵤᵢ)",
                    color='black', y=0.95)

        # Легенда
        lines, labels = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        legend = ax1.legend(lines + lines2, labels + labels2, loc='upper left',
                           labelcolor='black', prop={'size': 9})
        plt.setp(legend.get_texts(), color='black')

        # Специфичные аннотации подкласса
        self._add_plot_annotations(ax1, ax2)

        ax1.grid(True)
        return fig

    def generate_plot(self):
        """Сгенерировать график и отобразить в plot_label"""
        try:
            fig = self._create_plot_figure()
            if fig is None:
                self.plot_label.setText("Нет данных для построения графика.")
                return

            buf = io.BytesIO()
            plt.savefig(buf, format='png', bbox_inches='tight')
            buf.seek(0)
            plt.close(fig)

            pixmap = QPixmap()
            pixmap.loadFromData(buf.getvalue(), "PNG")
            self.plot_label.setPixmap(pixmap.scaled(
                self.plot_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))
            self.plot_pixmap = pixmap
        except Exception as e:
            QMessageBox.critical(self, "Ошибка построения графика",
                               f"Не удалось построить график: {type(e).__name__}: {e}")
            self.plot_label.setText("Ошибка при построении графика.")
            self.plot_pixmap = None

    def _save_plot_for_report(self, filename):
        """Сохранить график в файл для отчёта"""
        if self.time is None or len(self.time) == 0:
            return
        fig = self._create_plot_figure()
        if fig is None:
            return
        plt.savefig(filename, format='png', bbox_inches='tight', dpi=150)
        plt.close(fig)

    # -----------------------------------------------------------------------
    # Адаптивная временная сетка
    # -----------------------------------------------------------------------
    def _generate_adaptive_time_grid(self, t_start, t_end, activation_time=None,
                                      dt_max=50, dt_min=1):
        """Генерация адаптивной временной сетки с уменьшением шага к моменту активации"""
        time_points = [t_start]
        current_t = t_start

        while current_t < t_end:
            if activation_time is not None:
                dist_to_activation = abs(activation_time - current_t)
                if dist_to_activation > dt_max:
                    dt = dt_max
                else:
                    ratio = dist_to_activation / dt_max
                    dt = dt_min + (dt_max - dt_min) * (ratio ** 2)
                    dt = max(dt_min, min(dt, dt_max))
            else:
                dt = dt_max

            next_t = min(current_t + dt, t_end)

            if activation_time is not None and current_t < activation_time < next_t:
                time_points.append(activation_time)
                current_t = activation_time
            elif next_t > current_t:
                time_points.append(next_t)
                current_t = next_t
            else:
                break

            if activation_time is not None and current_t == activation_time:
                next_after = min(current_t + dt_min, t_end)
                if next_after > current_t:
                    time_points.append(next_after)
                    current_t = next_after

        return np.array(time_points)

    # -----------------------------------------------------------------------
    # Экспорт отчётов и сохранение графика
    # -----------------------------------------------------------------------
    def export_report(self):
        """Экспорт результатов расчёта в Markdown файл."""
        if self.time is None or len(self.time) == 0:
            QMessageBox.warning(self, "Ошибка экспорта",
                              "Нет данных для экспорта. Сначала выполните расчёт.")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить отчёт", "report.md",
            "Markdown File (*.md);;All Files (*)")
        if file_path:
            try:
                report_dir = os.path.dirname(file_path)
                plot_filename = os.path.join(report_dir, "dTu_plot.png")
                self._save_plot_for_report(plot_filename)
                plot_relative_path = os.path.basename(plot_filename)
                report_content = self._generate_report_content(plot_relative_path)
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(report_content)
                QMessageBox.information(self, "Экспорт завершён",
                                       f"Отчёт успешно сохранён в:\n{file_path}\n\n"
                                       f"График сохранён в:\n{plot_filename}")
            except Exception as e:
                QMessageBox.critical(self, "Ошибка экспорта",
                                   f"Не удалось сохранить отчёт: {type(e).__name__}: {e}")

    def export_report_docx(self):
        """Экспорт результатов расчёта в DOCX через Pandoc."""
        if self.time is None or len(self.time) == 0:
            QMessageBox.warning(self, "Ошибка экспорта",
                              "Нет данных для экспорта. Сначала выполните расчёт.")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить отчёт в DOCX", "report.docx",
            "Word Document (*.docx);;All Files (*)")
        if file_path:
            try:
                import tempfile
                from md_to_docx import MarkdownToDocxConverter

                report_dir = os.path.dirname(file_path)
                plot_filename = os.path.join(report_dir, "dTu_plot.png")
                self._save_plot_for_report(plot_filename)

                report_content = self._generate_report_content(os.path.basename(plot_filename))

                temp_md = os.path.join(tempfile.gettempdir(),
                                       f"temp_report_{os.getpid()}.md")
                with open(temp_md, 'w', encoding='utf-8') as f:
                    f.write(report_content)

                try:
                    converter = MarkdownToDocxConverter(
                        use_pandoc=True,
                        pandoc_path=pandoc_exe if os.path.isfile(pandoc_exe) else None)
                    success = converter.convert(temp_md, file_path,
                                               preserve_images=True, image_folder=report_dir)
                    if success:
                        QMessageBox.information(self, "Экспорт завершён",
                                               f"Отчёт DOCX успешно сохранён в:\n{file_path}")
                    else:
                        QMessageBox.warning(self, "Упрощённая конвертация",
                                           "Pandoc не найден. Конвертация выполнена в упрощённом режиме.")
                finally:
                    if os.path.exists(temp_md):
                        os.unlink(temp_md)
            except Exception as e:
                QMessageBox.critical(self, "Ошибка экспорта",
                                   f"Не удалось сохранить отчёт DOCX: {type(e).__name__}: {e}")

    def save_plot(self):
        """Сохранить график в PNG."""
        if self.plot_pixmap is None:
            QMessageBox.warning(self, "Ошибка сохранения",
                              "Нет графика для сохранения. Сначала выполните расчёт.")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить график", "dTu_plot.png", "PNG Image (*.png);;All Files (*)")
        if file_path:
            try:
                self.plot_pixmap.save(file_path, "PNG")
            except Exception as e:
                QMessageBox.critical(self, "Ошибка сохранения",
                                   f"Не удалось сохранить график: {e}")


# ============================================================================
# ВКЛАДКА 1: Расчёт для спринклера
# ============================================================================
class SprinklerTabWidget(BaseCalcTab):
    """Вкладка расчёта времени активации спринклерного оросителя."""

    def __init__(self):
        super().__init__()
        self._setup_ui()

    def _init_variables(self):
        super()._init_variables()
        self.sprinkler_type_dropdown = None
        self.K = None  # Коэффициент инерционности спринклера

    # -----------------------------------------------------------------------
    # UI
    # -----------------------------------------------------------------------
    def _setup_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)

        # === Левая колонка: ввод ===
        left_widget = QWidget()
        left_layout = QFormLayout(left_widget)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(10)

        header_label = QLabel("Введите значения\nпеременных")
        header_label.setStyleSheet("font-size: 14px; font-weight: bold; color: #0284c7;")
        left_layout.addWidget(header_label)

        self._create_input_field(left_layout, "Fpom_input", "Fпом", "500",
                                "Площадь помещения с очагом пожара, м²")
        self._create_input_field(left_layout, "Hpom_input", "Hпом", "3",
                                "Высота помещения, м")
        self._create_input_field(left_layout, "HRR_input", "HRR", "13.800",
                                "Низшая теплота сгорания, МДж/кг")
        self._create_input_field(left_layout, "v_input", "v", "0.0055",
                                "Линейная скорость распространения пламени, м/с")
        self._create_input_field(left_layout, "psi_yd_input", "ψуд", "0.015",
                                "Удельная массовая скорость выгорания, кг/(с·м²)")
        self._create_input_field(left_layout, "Cs_input", "Cs", "0.1",
                                "Размер ячейки, м")
        self._create_input_field(left_layout, "L_input", "L", "4",
                                "Нормативное расстояние между спринклерами, м")
        self._create_input_field(left_layout, "epsilon_input", "ε", "0.85",
                                "Коэффициент облучённости")

        # Dropdown для типа головки
        sprinkler_type_label = QLabel("Головка:")
        sprinkler_type_label.setStyleSheet("font-size: 14px;")
        self.sprinkler_type_dropdown = QComboBox()
        self.sprinkler_type_dropdown.addItems(["Стальная", "Медная", "Латунная"])
        self.sprinkler_type_dropdown.setCurrentText("Стальная")
        self.sprinkler_type_dropdown.setStyleSheet(self._get_input_style())
        left_layout.addRow(sprinkler_type_label, self.sprinkler_type_dropdown)

        self._create_input_field(left_layout, "k_input", "k", "2",
                                "Коэффициент отношения поверхности горючей нагрузки к площади")
        self._create_input_field(left_layout, "Tu_0_input", "Tu₀", "38",
                                "Максимально возможная температура года, °C")
        self._create_input_field(left_layout, "Tu_i_input", "Tuᵢ", "68",
                                "Критическая температура чувствительного элемента, °C")

        main_layout.addWidget(left_widget)

        # === Центральная колонка: график ===
        center_widget = QWidget()
        center_layout = QVBoxLayout(center_widget)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(10)

        main_heading = QLabel("Расчёт времени задержки, связанного с инерционностью АУПТ")
        main_heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_heading.setStyleSheet("font-size: 24px; font-weight: 100;")
        center_layout.addWidget(main_heading)

        self.plot_label = QLabel("График будет отображён здесь")
        self.plot_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.plot_label.setMinimumSize(800, 600)
        self.plot_label.setStyleSheet("border: 1px solid #cbd5e1; background-color: white;")
        center_layout.addWidget(self.plot_label)
        center_layout.addStretch(1)
        main_layout.addWidget(center_widget)

        # === Правая колонка: результаты ===
        right_widget = QWidget()
        right_layout = QFormLayout(right_widget)
        right_layout.setContentsMargins(10, 10, 10, 10)
        right_layout.setSpacing(10)

        result_heading = QLabel("Результаты")
        result_heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        result_heading.setStyleSheet("font-size: 14px; font-weight: bold; color: #0284c7;")
        right_layout.addWidget(result_heading)

        self._create_output_field(right_layout, "alpha_output", "α",
                                 "Коэффициент пропускания атмосферы")
        self._create_output_field(right_layout, "hu_output", "hᵤ",
                                 "Высота расположения термочувствительного элемента спринклера, м")
        self._create_output_field(right_layout, "theta_output", "θ",
                                 "Угловой коэффициент теплового переноса")
        self._create_output_field(right_layout, "tmax_output", "t_max",
                                 "Время охвата пожаром всей поверхности, с")
        self._create_output_field(right_layout, "t_result_output", "tобн_инерц",
                                 "Время задержки, связанное с инерционностью АУПТ, с")
        self._create_output_field(right_layout, "tT_result_output", "tпор",
                                 "Время достижения порогового значения срабатывания АУПТ, с")

        # Настройки отчёта
        report_settings_label = QLabel("Настройки отчёта")
        report_settings_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        report_settings_label.setStyleSheet(
            "font-size: 14px; font-weight: bold; color: #0284c7; margin-top: 15px;")
        right_layout.addWidget(report_settings_label)

        self._create_input_field(right_layout, "dt_input", "Δt (шаг)", "10",
                                "Шаг дискретизации для отчёта, с", is_float=False)
        self._create_input_field(right_layout, "t_min_input", "t min", "0",
                                "Нижний предел интегрирования, с", is_float=False)
        self._create_input_field(right_layout, "t_max_input", "t max", "300",
                                "Верхний предел интегрирования, с", is_float=False)

        main_layout.addWidget(right_widget)

    # -----------------------------------------------------------------------
    # ОДУ: простая модель dTu/dt = √u / K · (T - Tu)
    # -----------------------------------------------------------------------
    def sprinkler_sensor_temp(self, Tu, t, T_func):
        T = T_func(t)
        if T < self.Tu_0:
            return 0
        return np.sqrt(self.u_dynamic(T)) / self.K * (T - Tu)

    # -----------------------------------------------------------------------
    # Расчёт
    # -----------------------------------------------------------------------
    def calculate(self):
        try:
            # Парсинг входов
            self.Fpom = float(self.Fpom_input.text())
            self.Hpom = float(self.Hpom_input.text())
            self.HRR = float(self.HRR_input.text())
            self.v = float(self.v_input.text())
            self.psi_yd = float(self.psi_yd_input.text())
            self.Cs = float(self.Cs_input.text())
            self.L = float(self.L_input.text())
            self.epsilon = float(self.epsilon_input.text())
            self.k = float(self.k_input.text())
            self.Tu_0 = float(self.Tu_0_input.text())
            self.Tu_i = float(self.Tu_i_input.text())
            self.dt_report = int(float(self.dt_input.text()))
            self.t_min_default = int(float(self.t_min_input.text()))
            self.t_max_default = int(float(self.t_max_input.text()))

            if self.dt_report <= 0:
                raise ValueError("Шаг дискретизации должен быть положительным числом.")
            if not all(val > 0 for val in [self.Fpom, self.Hpom, self.HRR, self.v,
                                            self.psi_yd, self.Cs, self.L, self.epsilon,
                                            self.k, self.Tu_0, self.Tu_i]):
                raise ValueError("Все входные параметры должны быть положительными числами.")

            # Выбор K по типу головки
            sprinkler_type = self.sprinkler_type_dropdown.currentText()
            if sprinkler_type == "Стальная":
                self.K = np.sqrt((265 * 460) / 71)
            elif sprinkler_type == "Медная":
                self.K = np.sqrt((265 * 385) / 385)
            elif sprinkler_type == "Латунная":
                self.K = np.sqrt((265 * 375) / 110)
            else:
                self.K = 71

            # Промежуточные параметры
            self.hu = self.Hpom - self.Cs
            if self.hu <= 0:
                raise ValueError("Высота спринклера (hu) должна быть положительной (Hpom > Cs).")

            self.theta = np.arctan(self.L / self.hu)
            self.tmax = np.sqrt((self.k * self.Fpom) / (np.pi * self.v**2))

            # Lambda-функции
            self.phi_func = lambda t: np.sqrt(1 + self.v**2 * t**2)
            self.beta_val = np.sqrt(1 + self.theta * (np.pi / 180))
            self.Delta_func = lambda t: np.arctan(self.phi_func(t)) * np.arctan(self.beta_val)
            self.q_func = lambda t: (self.HRR * self.psi_yd * np.pi * self.v**2 * t**2
                                     if t < self.tmax
                                     else self.HRR * self.psi_yd * np.pi * self.v**2 * self.tmax**2)

            self.d = np.sqrt((4 * self.Fpom) / np.pi)
            self.alpha = 10e-4 * np.exp(-7 * 10e-4 * (self.L - 0.5 * self.d))

            # Временная сетка
            self.time = np.linspace(0, self.tmax * 2, 100000)

            # Температура газов (корреляция Томаса-Хинкли)
            self.temperatures_gas = [
                self.Tu_0 + self.temperature_rise(self.heat_release_rate(t))
                for t in self.time]

            # Критическое время (газ/среда)
            self.critical_time_gas = next(
                (t for t, temp in zip(self.time, self.temperatures_gas) if temp >= self.Tu_i),
                None)

            # Решение ОДУ
            self.Tu_solution = odeint(
                self.sprinkler_sensor_temp, self.Tu_0, self.time,
                args=(self.gas_temperature,))

            # Время активации (спринклер)
            self.x_mark_dTu, self.y_mark_dTu = None, None
            for i in range(len(self.Tu_solution)):
                if self.Tu_solution[i, 0] >= self.Tu_i:
                    self.x_mark_dTu = self.time[i]
                    self.y_mark_dTu = self.Tu_solution[i, 0]
                    break

            # Вывод результатов
            self.hu_output.setText(f"{self.hu:.4f}")
            self.theta_output.setText(f"{self.theta:.4f}")
            self.tmax_output.setText(f"{self.tmax:.4f}")
            self.alpha_output.setText(f"{self.alpha:.7f}")
            self.t_result_output.setText(
                f"{self.x_mark_dTu:.2f}" if self.x_mark_dTu is not None else "N/A")
            self.tT_result_output.setText(
                f"{self.critical_time_gas:.2f}" if self.critical_time_gas is not None else "N/A")

            # Авто-установка верхнего предела
            activation_time = self.x_mark_dTu if self.x_mark_dTu is not None else self.critical_time_gas
            if activation_time is not None:
                self.t_max_auto = int(activation_time) + 1
                self.t_max_input.setText(f"{self.t_max_auto}")
            else:
                self.t_max_auto = self.t_max_default

            self.has_results = True
            self.generate_plot()
            return True

        except ValueError as ve:
            QMessageBox.warning(self, "Ошибка ввода",
                              f"Пожалуйста, введите допустимые положительные числа!\n{ve}")
            self.has_results = False
            return False
        except ZeroDivisionError:
            QMessageBox.warning(self, "Ошибка расчёта",
                              "Деление на ноль. Проверьте входные параметры.")
            self.has_results = False
            return False
        except Exception as e:
            QMessageBox.critical(self, "Критическая ошибка",
                               f"Произошла непредвиденная ошибка: {type(e).__name__}: {e}")
            self.has_results = False
            return False

    # -----------------------------------------------------------------------
    # Отчёт для спринклера
    # -----------------------------------------------------------------------
    def _generate_report_content(self, plot_filename):
        dt_max = float(self.dt_input.text())
        dt_min = 0.1
        t_max_report = float(self.t_max_input.text())
        t_min_report = float(self.t_min_input.text())
        activation_time = self.x_mark_dTu if self.x_mark_dTu is not None else None

        time_points = self._generate_adaptive_time_grid(
            t_min_report, t_max_report, activation_time, dt_max, dt_min)

        Tu_interp = []
        T_gas_interp = []
        Tu_current = self.Tu_0

        for i, t in enumerate(time_points):
            T_gas = self.gas_temperature(t)
            T_gas_interp.append(T_gas)
            if i == 0:
                Tu_interp.append(Tu_current)
            else:
                t_prev = time_points[i - 1]
                dt = t - t_prev
                t_span = np.linspace(t_prev, t, max(2, int(dt / 0.01) + 1))
                tu_sol = odeint(self.sprinkler_sensor_temp, Tu_current, t_span,
                               args=(self.gas_temperature,))
                Tu_current = tu_sol[-1, 0]
                Tu_interp.append(Tu_current)

        Tu_interp = np.array(Tu_interp)
        T_gas_interp = np.array(T_gas_interp)
        u_values = [self.u_dynamic(T) for T in T_gas_interp]
        dTu_dt_values = []
        for i, t in enumerate(time_points):
            T = T_gas_interp[i]
            Tu = Tu_interp[i]
            if T < self.Tu_0:
                dTu_dt = 0
            else:
                u = u_values[i]
                dTu_dt = np.sqrt(u) / self.K * (T - Tu)
            dTu_dt_values.append(dTu_dt)

        report = []

        # ===================================================================
        # ЗАГОЛОВОК
        # ===================================================================
        report.append("# **Расчёт времени срабатывания спринклерного оросителя**\n")
        
        # ===================================================================
        # 1. ИСХОДНЫЕ ДАННЫЕ
        # ===================================================================
        report.append("**1. Исходные данные**\n")
        report.append("Расчёт выполняется на основе следующих входных параметров, характеризующих геометрию помещения, свойства горючей нагрузки и характеристики спринклерного оросителя.\n")
        report.append("| **Параметр** | **Обозначение** | **Значение** | **Ед. изм.** |")
        report.append("|-----------|-------------|----------|----------|")
        report.append(f"| Площадь помещения с очагом пожара | $F_{{пом}}$ | {self.Fpom:.2f} | м² |")
        report.append(f"| Высота помещения | $H_{{пом}}$ | {self.Hpom:.2f} | м |")
        report.append(f"| Низшая теплота сгорания | $HRR$ | {self.HRR:.3f} | МДж/кг |")
        report.append(f"| Линейная скорость распространения пламени | $v$ | {self.v:.4f} | м/с |")
        report.append(f"| Удельная массовая скорость выгорания | $\\psi_{{уд}}$ | {self.psi_yd:.4f} | кг/(с·м²) |")
        report.append(f"| Размер ячейки спринклера | $Cs$ | {self.Cs:.2f} | м |") # <-- Похуй, пусть будет "размер ячейки спринклера", я хз как ещё эту поебень обозвать
        report.append(f"| Расстояние между спринклерами | $L$ | {self.L:.2f} | м |")
        report.append(f"| Коэффициент облучённости | $\\varepsilon$ | {self.epsilon:.2f} | – |")
        report.append(f"| Материал головки спринклера | – | {self.sprinkler_type_dropdown.currentText()} | – |")
        report.append(f"| Коэффициент, характеризующий отношение поверхности горючей нагрузки к площади помещения | $k$ | {self.k:.0f} | – |")
        report.append(f"| Максимальная температура самого теплого периода года | $T_0$ | {self.Tu_0:.2f} | °C |")
        report.append(f"| Критическая температура срабатывания спринклера | $T_{{ui}}$ | {self.Tu_i:.2f} | °C |")
        report.append("")

        # ===================================================================
        # 2. РАСЧЁТНЫЕ ПАРАМЕТРЫ
        # ===================================================================
        report.append("## **2. Расчётные (производные) параметры**\n")
        report.append("На основе исходных данных вычисляются промежуточные величины, имеющие самостоятельный физический и геометрический смысл.\n")

        report.append("**2.1. Высота расположения спринклера**\n")
        report.append("Высота $h_u$ определяет вертикальную позицию термочувствительного элемента спринклера относительно уровня пола. Спринклер устанавливается не непосредственно на потолке, а на некотором расстоянии от него – это расстояние задаётся размером ячейки $C_s$. Таким образом, высота спринклера равна разности высоты помещения и размера ячейки:\n")
        report.append("$$")
        report.append(f"h_u = H_{{пом}} - Cs = {self.Hpom:.2f} - {self.Cs:.2f} = {self.hu:.4f} \\text{{ м}}")
        report.append("$$\n")
        report.append("Физический смысл параметра $h_u$ состоит в том, что он определяет высоту формирования теплового потока от продуктов горения, поднимающихся от очага пожара за счёт архимедовой (термогравитационной) силы. При увеличении высоты установки спринклера возрастает протяжённость пути газового потока, что ведёт к его более значительному охлаждению вследствие теплообмена с окружающим воздухом.\n")

        report.append("**2.2. Угловой коэффициент**\n")
        report.append("Угловой коэффициент $\\theta$ характеризует геометрическое соотношение между горизонтальным расстоянием до соседнего спринклера и высотой расположения. Он определяется как арктангенс отношения расстояния между спринклерами к высоте:\n")
        report.append("$$")
        report.append(f"\\theta = \\arctan\\left(\\frac{{L}}{{h_u}}\\right) = \\arctan\\left(\\frac{{{self.L:.2f}}}{{{self.hu:.4f}}}\\right) = {self.theta:.6f} \\text{{ рад}} = {np.degrees(self.theta):.4f}°")
        report.append("$$\n")
        report.append("Геометрический смысл угла $\\theta$ заключается в задании направления от данного спринклера до соседнего в вертикальной плоскости. Этот угол влияет на угловую структуру теплового излучения и определяет, какая доля излучаемой энергии достигает чувствительного элемента.\n")

        report.append("**2.3. Время охвата пожара**\n")
        report.append("Время $t_{{max}}$ – это момент, когда фронт пламени достигает границ расчётной площади горючей нагрузки. До этого момента площадь горения растёт по закону круга $S = \\pi (vt)^2$, после – остаётся постоянной. Время охвата определяется из условия $\\pi (v t_{{max}})^2 = k \\cdot F_{{пом}}$:\n")
        report.append("$$")
        report.append(f"t_{{max}} = \\sqrt{{\\frac{{k \\cdot F_{{пом}}}}{{\\pi \\cdot v^2}}}} = \\sqrt{{\\frac{{{self.k:.2f} \\cdot {self.Fpom:.2f}}}{{\\pi \\cdot {self.v:.4f}^2}}}} = {self.tmax:.4f} \\text{{ с}}")
        report.append("$$\n")
        report.append("Ключевой момент, разделяющий фазу роста пожара и фазу стационарного горения состоит в том, что до момента $t_{{\max}}$ пожар развивается – мощность тепловыделения растёт квадратично со временем. После $t_{{\max}}$ вся доступная горючая нагрузка в помещении считается охваченной пламенем, и мощность пожара стабилизируется (выходит на квазистационарный режим). Это ключевой момент, разделяющий фазу роста пожара и фазу стационарного горения.\n")

        report.append("**2.4. Эквивалентный диаметр очага**\n")
        report.append("Эквивалентный диаметр $d$ – это диаметр круга, площадь которого равна площади помещения. Используется для расчёта коэффициента пропускания атмосферы:\n")
        report.append("$$")
        report.append(f"d = \\sqrt{{\\frac{{4 \\cdot F_{{пом}}}}{{\\pi}}}} = \\sqrt{{\\frac{{4 \\cdot {self.Fpom:.2f}}}{{\\pi}}}} = {self.d:.4f} \\text{{ м}}")
        report.append("$$\n")

        report.append("**2.5. Коэффициент пропускания атмосферы**\n")
        report.append("Коэффициент $\\alpha$ характеризует ослабление теплового излучения при прохождении через воздушную среду между очагом пожара и спринклером. Воздух не является абсолютно прозрачным для теплового излучения, в связи с чем часть энергии поглощается и рассеивается молекулами газов, взвешенными частицами сажи и аэрозолями. Ослабление описывается экспоненциальным законом:\n")
        report.append("$$")
        report.append(f"\\alpha = 10^{{-4}} \\cdot \\exp\\left(-7 \\cdot 10^{{-4}} \\cdot (L - 0.5 \\cdot d)\\right) = 10^{{-4}} \\cdot \\exp\\left(-7 \\cdot 10^{{-4}} \\cdot ({self.L:.2f} - 0.5 \\cdot {self.d:.4f})\\right) = {self.alpha:.7f}")
        report.append("$$\n")
        report.append("Коэффициент $\\alpha$ входит в экспоненту ослабления $e^{-\\alpha h_u}$, аналогично закону Бугера-Ламберта-Бера в оптике. Чем больше расстояние и чем выше запылённость среды, тем сильнее ослабляется излучение.\n")

        report.append("**2.6. Коэффициент тепловой инерционности**\n")
        report.append("Коэффициент $K_u$ характеризует тепловую инерцию термочувствительного элемента спринклера. Он зависит от теплоёмкости $c$, плотности $\\rho$ и характерного размера $r$ материала колбы:\n")
        report.append("$$")
        report.append(f"K_u = {self.K:.4f} \\text{{ }} \\sqrt{{\\text{{м}} \\cdot \\text{{с}}}}/\\text{{К}}")
        report.append("$$\n")
        report.append(f"Тип головки: **{self.sprinkler_type_dropdown.currentText()}**.\n\n")
        report.append(f"Величина коэффициента $K_u$ характеризует тепловую инерционность термочувствительного элемента спринклерного оросителя. Более высокое значение $K_u$ соответствует замедленному прогреву чувствительного элемента при фиксированной разности температур между газовой средой и материалом колбы. Данный параметр выполняет роль постоянной времени в динамической модели теплообмена и определяет скорость реакции спринклера на изменение температурного режима окружающей среды.\n")

        # ===================================================================
        # 3. МАТЕМАТИЧЕСКАЯ МОДЕЛЬ
        # ===================================================================
        report.append("## **3. Математическая модель расчета времени сработки спранклера, связанного с инерциооностью обнаружения пожара**\n")
        report.append("Модель основана на системе взаимосвязанных уравнений, описывающих физику развития пожара, теплопередачу и срабатывание спринклера.\n")

        report.append("**3.1. Тепловая мощность пожара**\n")
        report.append("Тепловая мощность пожара $Q(t)$ – это количество тепловой энергии, выделяющейся в единицу времени. Она определяется произведением массовой скорости выгорания и теплоты сгорания. Массовая скорость выгорания, в свою очередь, равна произведению удельной массовой скорости $\\psi_{{уд}}$ на текущую площадь горения $S(t) = \\pi (vt)^2$:\n")
        report.append("$$")
        report.append(f"Q(t) = HRR \\cdot \\psi_{{уд}} \\cdot \\pi \\cdot v^2 \\cdot t^2 \\cdot n, \\quad t < t_{{max}}")
        report.append("$$\n")
        report.append("где $n = 0.93$ – коэффициент полноты сгорания, учитывающий, что не вся горючая нагрузка выгорает полностью. Этот коэффициент учитывает, что часть вещества может не прореагировать из-за недостатка кислорода, неполного перемешивания или других пожародинамических факторов.\n")
        report.append("После достижения $t_{{max}}$ мощность стабилизируется:\n")
        report.append("$$")
        report.append(f"Q(t) = HRR \\cdot \\psi_{{уд}} \\cdot \\pi \\cdot v^2 \\cdot t_{{max}}^2 \\cdot n, \\quad t \\geq t_{{max}}")
        report.append("$$\n")
        report.append(f"Размерность: $[HRR] = \\text{{МДж/кг}}$, $[\\psi_{{уд}}] = \\text{{кг/(с·м²)}}$, $[\\pi v^2 t^2] = \\text{{м²}}$.\n")
        report.append(f"Произведение: $\\text{{МДж/кг}} \\cdot \\text{{кг/(с·м²)}} \\cdot \\text{{м²}} = \\text{{МДж/с}} = \\text{{МВт}}$$. Умножение на 1000 даёт кВт.\n")

        report.append("**3.2. Температура газовой среды под потолком (корреляция Томаса-Хинкли)**\n")
        report.append("Температура газов $T(t)$ под потолком помещения определяется с использованием эмпирической корреляции Томаса-Хинкли, которая связывает превышение температуры над фоновым уровнем с мощностью пожара и высотой помещения:\n")
        report.append("$$")
        report.append(r"T(t) = T_0 + 16.9 \cdot \frac{Q(t)^{2/3}}{h_u^{5/3}}")
        report.append("$$\n")
        report.append("При развитии очага горения продукты сгорания, нагретые до высокой температуры, поднимаются вверх под действием архимедовой силы и формируют конвективную колонну. Достигнув потолочного перекрытия, газовый поток растекается в горизонтальном направлении, образуя под потолком прогретый слой. Температурное состояние данного слоя определяется балансом между энергией, поступающей от очага, и интенсивностью теплообмена с окружающим пространством. Показатель степени $2/3$ при мощности $Q$ в числителе обусловлен турбулентным режимом конвективного течения, при котором рост энерговыделения сопровождается существенно более медленным повышением температуры. Эмпирический множитель $16.9$ получен из обработки экспериментальных данных для свободных конвективных струй. Показатель $5/3$ при высоте $h_u$ в знаменателе отражает закономерность геометрического расширения восходящего потока по мере удаления от источника тепловыделения.\n")

        report.append("**3.3. Скорость газового потока (архимедова модель)**\n")
        report.append("Скорость восходящего конвективного потока $u(t)$ определяется разностью плотностей горячего и холодного воздуха. Из уравнения состояния идеального газа $\\rho = p/(RT)$ следует, что при постоянном давлении плотность обратно пропорциональна абсолютной температуре. Разность плотностей создаёт подъёмную (архимедову) силу, которая ускоряет газ:\n")
        report.append("$$")
        report.append(r"u(t) = \sqrt{2 \cdot g \cdot h_u \cdot \frac{T(t) - T_0}{T_0 + 273.15}}")
        report.append("$$\n")
        report.append("Формула аналогична формуле Торричелли для скорости истечения жидкости из отверстия, но вместо разности давлений используется разность плотностей, обусловленная разностью температур. Ускорение свободного падения $g = 9.81$ м/с² – источник движущей силы конвекции.\n")
        report.append("Температура $T(t)$ в данной формуле подставляется в абсолютной шкале Кельвина путём прибавления $273.15$ к значению в градусах Цельсия, поскольку отношение температур в уравнении состояния идеального газа имеет физический смысл исключительно для абсолютной шкалы. В случае, когда $T \\leq T_0$, скорость восходящего потока принимается равной нулю ввиду отсутствия подъёмной силы и, как следствие, конвективного течения.\n")

        report.append("**3.4. Основное дифференциальное уравнение нагрева термочувствительного элемента спринклера**\n")
        report.append("Изменение температуры термочувствительного элемента спринклера $T_u(t)$ описывается обыкновенным дифференциальным уравнением первого порядка, следующим из закона теплоотдачи Ньютона – Рихмана:\n")
        report.append("$$")
        report.append(r"\frac{dT_u}{dt} = \frac{\sqrt{u}}{K_u} \cdot (T - T_u)")
        report.append("$$\n")
        report.append("Величина $(T - T_u)$ представляет собой движущую силу процесса теплопередачи: чем выше температура газа относительно температуры элемента, тем интенсивнее его нагрев. Данное соотношение является линейной аппроксимацией конвективного теплообмена, корректной при малых значениях числа Био.\n\n")
        report.append("Множитель $\\sqrt{u}$ обусловлен тем, что коэффициент теплоотдачи при вынужденной конвекции пропорционален $\\sqrt{\\text{Re}}$, где $\\text{Re} \\sim u$ – критерий Рейнольдса. Следовательно, $\\alpha_{\\text{тепло}} \\sim \\sqrt{u}$, что отражает повышение интенсивности теплопередачи с ростом скорости обтекания колбы горячими газами.\n\n")
        report.append("Коэффициент инерционности $K_u$ находится в знаменателе, поскольку возрастание тепловой инерции материала (определяемой теплоёмкостью, плотностью и геометрией чувствительного элемента) замедляет его нагрев.\n\n")
        report.append("В модель введено ограничение, согласно которому при $T < T_0$ производная $\\frac{dT_u}{dt}$ принимается равной нулю. Данное условие обеспечивает физическую корректность, поскольку в условиях пожара термочувствительный элемент не может охлаждаться ниже начальной температуры окружающей среды.\n")

        report.append("**3.5. Численный метод решения**\n")
        report.append("Дифференциальное уравнение интегрируется численно с применением метода обратных разностных формул (BDF – Backward Differentiation Formulas). Данный метод относится к классу неявных многошаговых схем и характеризуется следующими свойствами:\n\n")
        report.append("- Метод является A-устойчивым, что обеспечивает устойчивость при решении жёстких систем обыкновенных дифференциальных уравнений, особенно вблизи момента срабатывания спринклера, где производная $dT_u/dt$ претерпевает резкие изменения.\n")
        report.append("- Порядок точности метода адаптивный: порядок $k$ (от 1 до 5) автоматически выбирается на основе локальной оценки ошибки, обеспечивая оптимальное соотношение точности и вычислительных затрат.\n")
        report.append("- Шаг интегрирования адаптивный: шаг по времени уменьшается на участках с высокой скоростью изменения $dT_u/dt$ и увеличивается в квазистационарных режимах, что повышает эффективность расчёта.\n\n")
        report.append(f"Численное решение получено на временном интервале $[0; {t_max_report:.0f}]$ с автоматическим адаптивным шагом дискретизации в диапазоне от {dt_min} с до {dt_max} с.\n")

        # ===================================================================
        # 4. ЧИСЛЕННОЕ РЕШЕНИЕ – ПОДСТАНОВКИ
        # ===================================================================
        report.append("## 4. Численное решение уравнений\n")
        report.append(f"Ниже приведены детальные вычисления для каждой точки временной сетки. Шаг интегрирования $\\Delta t$ адаптируется автоматически: он уменьшается вблизи момента срабатывания спринклера для повышения точности и увеличивается на квазистационарных участках.\n")

        prev_t_report = t_min_report
        activated = False
        for i in range(len(time_points)):
            t = time_points[i]
            T = T_gas_interp[i]
            Tu = Tu_interp[i]
            u = u_values[i]
            dTu_dt = dTu_dt_values[i]
            dt_current = t - prev_t_report if i > 0 else 0
            prev_t_report = t

            # Проверяем срабатывание
            if Tu >= self.Tu_i and not activated:
                activated = True

            if activated and Tu < self.Tu_i:
                # Уже было срабатывание, но Tu упал ниже – всё равно останавливаем
                break

            if activated:
                # Последняя точка – срабатывание, добавляем маркер и выходим
                report.append(f"### 4.{i+1}. Момент времени $t = {t:.2f}$ с (шаг $\\Delta t = {dt_current:.2f}$ с)\n")

                q_val = self.q_func(t)
                Q_val = self.heat_release_rate(t)
                report.append("Тепловая мощность пожара определяется по формуле\n")
                report.append("$$")
                report.append(f"Q({t:.2f}) = {self.HRR:.3f} \\cdot {self.psi_yd:.3f} \\cdot \\pi \\cdot {self.v:.4f}^2 \\cdot {t:.2f}^2 \\cdot 0.93 = {Q_val:.4f} \\text{{ кВт}}")
                report.append("$$\n")
                if t >= self.tmax:
                    report.append(f"Поскольку $t = {t:.2f} \\geq t_{{max}} = {self.tmax:.4f}$, мощность достигла максимального значения $Q_{{max}} = {self.heat_release_rate(self.tmax):.4f}$ кВт и далее не изменяется.\n\n")
                else:
                    report.append(f"Так как $t = {t:.2f} < t_{{max}} = {self.tmax:.4f}$, пожар находится в стадии роста мощности.\n\n")

                report.append("Температура газовой среды в слое дыма вычисляется по корреляции, учитывающей мощность пожара и высоту расположения спринклера:\n")
                report.append("$$")
                report.append(f"T({t:.2f}) = {self.Tu_0:.2f} + 16.9 \\cdot \\frac{{{Q_val:.4f}^{{2/3}}}}{{{self.hu:.4f}^{{5/3}}}} = {T:.4f} \\text{{ °C}}")
                report.append("$$\n")

                T_amb_K = self.Tu_0 + 273.15
                T_K = T + 273.15
                delta_T = T_K - T_amb_K
                report.append("Скорость конвективного газового потока, обтекающего термочувствительный элемент, определяется из условия равенства кинетической энергии подъёмной силе:\n")
                report.append("$$")
                if delta_T > 0:
                    report.append(f"u({t:.2f}) = \\sqrt{{2 \\cdot {self.g} \\cdot {self.hu:.4f} \\cdot \\frac{{{T:.4f} - {self.Tu_0:.2f}}}{{{T_amb_K:.2f}}}}} = \\sqrt{{{2 * self.g * self.hu * delta_T / T_amb_K:.6f}}} = {u:.4f} \\text{{ м/с}}")
                else:
                    report.append(f"u({t:.2f}) = 0 \\text{{ м/с}} \\quad (T \\leq T_0, \\text{{ нет конвекции}})")
                report.append("$$\n")

                report.append("Скорость нагрева термочувствительного элемента прямо пропорциональна разности температур газа и элемента, а также корню из скорости потока, и обратно пропорциональна коэффициенту инерционности:\n")
                report.append("$$")
                if T >= self.Tu_0:
                    report.append(f"\\frac{{dT_u}}{{dt}}\\bigg|_{{t={t:.2f}}} = \\frac{{\\sqrt{{{u:.4f}}}}}{{{self.K:.4f}}} \\cdot ({T:.4f} - {Tu:.4f}) = {dTu_dt:.6f} \\text{{ °C/с}}")
                else:
                    report.append(f"\\frac{{dT_u}}{{dt}}\\bigg|_{{t={t:.2f}}} = 0 \\text{{ °C/с}} \\quad (T < T_0)")
                report.append("$$\n")
                report.append(f"**✅ СРАБАТЫВАНИЕ** – температура термочувствительного элемента достигла порога $T_{{ui}} = {self.Tu_i:.2f}$ °C. Расчёт прекращён.\n")
                break

            report.append(f"### 4.{i+1}. Момент времени $t = {t:.2f}$ с (шаг $\\Delta t = {dt_current:.2f}$ с)\n")

            q_val = self.q_func(t)
            Q_val = self.heat_release_rate(t)
            report.append("Тепловая мощность пожара определяется по формуле\n")
            report.append("$$")
            report.append(f"Q({t:.2f}) = {self.HRR:.3f} \\cdot {self.psi_yd:.3f} \\cdot \\pi \\cdot {self.v:.4f}^2 \\cdot {t:.2f}^2 \\cdot 0.93 = {Q_val:.4f} \\text{{ кВт}}")
            report.append("$$\n")
            if t >= self.tmax:
                report.append(f"Поскольку $t = {t:.2f} \\geq t_{{max}} = {self.tmax:.4f}$, мощность достигла максимального значения $Q_{{max}} = {self.heat_release_rate(self.tmax):.4f}$ кВт и далее не изменяется.\n\n")
            else:
                report.append(f"Так как $t = {t:.2f} < t_{{max}} = {self.tmax:.4f}$, пожар находится в стадии роста мощности.\n\n")

            report.append("Температура газовой среды в слое дыма вычисляется по корреляции, учитывающей мощность пожара и высоту расположения спринклера:\n")
            report.append("$$")
            report.append(f"T({t:.2f}) = {self.Tu_0:.2f} + 16.9 \\cdot \\frac{{{Q_val:.4f}^{{2/3}}}}{{{self.hu:.4f}^{{5/3}}}} = {T:.4f} \\text{{ °C}}")
            report.append("$$\n")

            T_amb_K = self.Tu_0 + 273.15
            T_K = T + 273.15
            delta_T = T_K - T_amb_K
            report.append("Скорость конвективного газового потока, обтекающего термочувствительный элемент, определяется из условия равенства кинетической энергии подъёмной силе:\n")
            report.append("$$")
            if delta_T > 0:
                report.append(f"u({t:.2f}) = \\sqrt{{2 \\cdot {self.g} \\cdot {self.hu:.4f} \\cdot \\frac{{{T:.4f} - {self.Tu_0:.2f}}}{{{T_amb_K:.2f}}}}} = \\sqrt{{{2 * self.g * self.hu * delta_T / T_amb_K:.6f}}} = {u:.4f} \\text{{ м/с}}")
            else:
                report.append(f"u({t:.2f}) = 0 \\text{{ м/с}} \\quad (T \\leq T_0, \\text{{ нет конвекции}})")
            report.append("$$\n")

            report.append("Скорость нагрева термочувствительного элемента прямо пропорциональна разности температур газа и элемента, а также корню из скорости потока, и обратно пропорциональна коэффициенту инерционности:\n")
            report.append("$$")
            if T >= self.Tu_0:
                report.append(f"\\frac{{dT_u}}{{dt}}\\bigg|_{{t={t:.2f}}} = \\frac{{\\sqrt{{{u:.4f}}}}}{{{self.K:.4f}}} \\cdot ({T:.4f} - {Tu:.4f}) = {dTu_dt:.6f} \\text{{ °C/с}}")
            else:
                report.append(f"\\frac{{dT_u}}{{dt}}\\bigg|_{{t={t:.2f}}} = 0 \\text{{ °C/с}} \\quad (T < T_0)")
            report.append("$$\n")

        # ===================================================================
        # 5. ТАБЛИЦА РЕЗУЛЬТАТОВ
        # ===================================================================
        report.append("## **5. Сводная таблица результатов**\n")
        report.append("| **Время, с** | **Шаг $\\Delta t$, с** | **$T$ газов, °C** | **$T_u$ спринклера, °C** | **$u$, м/с** | **$dT_u/dt$, °C/с** | **Статус** |")
        report.append("|----------|-----------|-------------|-------------------|---------|--------------|--------|")

        prev_t = t_min_report
        activated_in_table = False
        for i, t in enumerate(time_points):
            T = T_gas_interp[i]
            Tu = Tu_interp[i]
            u = u_values[i]
            dTu_dt = dTu_dt_values[i]
            dt_current = t - prev_t if i > 0 else 0
            prev_t = t

            if Tu >= self.Tu_i and not activated_in_table:
                status = "✅ СРАБАТЫВАНИЕ"
                activated_in_table = True
                report.append(f"| {t:.2f} | {dt_current:.2f} | {T:.4f} | {Tu:.4f} | {u:.4f} | {dTu_dt:.6f} | {status} |")
                break
            elif T >= self.Tu_i:
                status = "⚠️ $T > T_{{ui}}$"
            else:
                status = ""

            report.append(f"| {t:.2f} | {dt_current:.2f} | {T:.4f} | {Tu:.4f} | {u:.4f} | {dTu_dt:.6f} | {status} |")

        report.append("")

        # ===================================================================
        # 6. ИТОГОВЫЕ РЕЗУЛЬТАТЫ
        # ===================================================================
        report.append("## 6. Итоговые результаты\n")

        # Формирование строк с проверкой на None
        tpor_str = f"{self.critical_time_gas:.2f}" if self.critical_time_gas is not None else "N/A"
        tiner_str = f"{self.x_mark_dTu:.2f}" if self.x_mark_dTu is not None else "N/A"

        # Полное время срабатывания: t_АУПТ = t_пор + (t_инерц - t_пор)
        if self.x_mark_dTu is not None and self.critical_time_gas is not None:
            delta_t = self.x_mark_dTu - self.critical_time_gas
            total_str = f"{self.critical_time_gas:.2f} + ({self.x_mark_dTu:.2f} - {self.critical_time_gas:.2f})"
        elif self.x_mark_dTu is not None:
            total_str = f"{self.x_mark_dTu:.2f}"
        else:
            total_str = "N/A"

        report.append(f"**Время достижения газовой средой пороговой температуры** $T_{{ui}} = {self.Tu_i:.2f}$ °C: $t_{{пор}} = {tpor_str}$ с\n")
        report.append(f"**Время прогрева термочувствительного элемента** от $T_0 = {self.Tu_0:.2f}$ °C до $T_{{ui}}$: $t_{{инерц}} = {tiner_str}$ с\n")
        report.append(f"**Полное время срабатывания спринклера** $t_{{АУПТ}} = {total_str} = {self.x_mark_dTu:.2f}$ с\n\n")

        report.append("Согласно пункту 8 Приложения 11 Методики МЧС №1140, расчётное время срабатывания автоматической установки пожаротушения определяется как\n")
        report.append("$$")
        report.append(r"t_{АУПТ} = t_{пор} + t_{инерц}^{АУПТ} + t_{задерж}^{АУПТ}")
        report.append("$$\n")

        if self.critical_time_gas is not None and self.x_mark_dTu is not None:
            delta_t = self.x_mark_dTu - self.critical_time_gas
            report.append("Подставляя результаты численного расчёта:\n")
            report.append("$$")
            report.append(
                f"t_{{АУПТ}} = {self.critical_time_gas:.2f} + ({self.x_mark_dTu:.2f} - {self.critical_time_gas:.2f}) + 0 = {self.x_mark_dTu:.2f} \\text{{ с}}")
            report.append("$$\n")
            report.append(
                f"Процесс срабатывания спринклерного оросителя развивается следующим образом. С момента возникновения "
                f"очага пожара температура газового слоя под перекрытием монотонно возрастает и достигает "
                f"порогового значения $T_{{ui}} = {self.Tu_i:.2f}$ °C через $t_{{пор}} = {self.critical_time_gas:.2f}$ с. "
                f"Начиная с этого момента термочувствительный элемент оросителя находится в среде с температурой "
                f"не ниже порога срабатывания. Тепловая инерционность колбы, характеризуемая коэффициентом "
                f"$K_u = {self.K:.4f}$ $\\sqrt{{\\text{{м}} \\cdot \\text{{с}}}}/\\text{{К}}$, обуславливает отставание "
                f"температуры элемента от температуры окружающего газа. Дополнительное время, необходимое для нагрева "
                f"колбы от температуры $T_u(t_{{пор}})$ до $T_{{ui}}$, вычисляется как разность между абсолютным "
                f"временем достижения элементом пороговой температуры и моментом, когда этой же температуры достиг газ:\n")
            report.append("$$")
            report.append(
                f"\\Delta t_{{нагрева}} = t_{{инерц}} - t_{{пор}} = {self.x_mark_dTu:.2f} - {self.critical_time_gas:.2f} "
                f"= {delta_t:.2f} \\text{{ с}}")
            report.append("$$\n")
            report.append(
                f"Полное время срабатывания автоматической установки пожаротушения складывается из времени прогрева "
                f"газовой среды до порога и дополнительного времени нагрева термочувствительного элемента:\n")
            report.append("$$")
            report.append(
                f"t_{{АУПТ}} = t_{{пор}} + \\Delta t_{{нагрева}} + t_{{задерж}}^{{АУПТ}} = {self.critical_time_gas:.2f} + {delta_t:.2f} + 0 "
                f"= {self.x_mark_dTu:.2f} \\text{{ с}}")
            report.append("$$\n")
            report.append("С учётом технологической задержки на срабатывание для различных уровней обеспечения:\n")
            report.append("$$")
            tneh_f1 = self.critical_time_gas + delta_t + 60
            tneh_f2_f5 = self.critical_time_gas + delta_t + 30
            report.append(
                f"t_{{н.э.}}^{{Ф1}} = t_{{АУПТ}} + 60 = {self.x_mark_dTu:.2f} + 60 = {tneh_f1:.2f} \\text{{ с}}")
            report.append("$$\n")
            report.append("$$")
            report.append(
                f"t_{{н.э.}}^{{Ф2-Ф5}} = t_{{АУПТ}} + 30 = {self.x_mark_dTu:.2f} + 30 = {tneh_f2_f5:.2f} \\text{{ с}}")
            report.append("$$\n")
        else:
            report.append("Не удалось определить время срабатывания. Температура газовой среды не достигает "
                          f"порогового значения $T_{{ui}} = {self.Tu_i:.2f}$ °C на заданном временном интервале.\n")

        report.append(f"Технологическая задержка для спринклерных систем отсутствует ($t_{{\\text{{задерж}}}}^{{\\text{{АУПТ}}}} = 0$).\n")

        # ===================================================================
        # 7. ГРАФИК
        # ===================================================================
        if plot_filename is not None:
            report.append("## **7. График прогрева**\n")
            report.append(f"![]({plot_filename})\n")
            report.append(f"*Рисунок 1 – Зависимость температуры термочувствительного элемента спринклера $T_u(t)$ и температуры газовой среды $T(t)$ от времени. Чёрная кривая – нагрев спринклера (левая ось), красная кривая – температура газов (правая ось). Горизонтальные линии – порог срабатывания $T_{{ui}} = {self.Tu_i:.2f}$°C.*\n")

        # ===================================================================
        # 8. ВЫВОД
        # ===================================================================
        report.append("## **8. Вывод**\n")
        if self.critical_time_gas and self.x_mark_dTu:
            delta_t = self.x_mark_dTu - self.critical_time_gas
            report.append(f"На основании проведённого численного решения дифференциального уравнения теплопередачи установлено, что время срабатывания спринклерного оросителя составляет **{self.x_mark_dTu:.2f} с**.\n\n")
            report.append(f"Температура газов под потолком достигает порогового значения $T_{{ui}} = {self.Tu_i:.2f}$°C через **{self.critical_time_gas:.2f} с** от начала пожара. Однако термочувствительный элемент спринклера, обладая тепловой инерцией ($K_u = {self.K:.4f}$ $\\sqrt{{\\text{{м}} \\cdot \\text{{с}}}}/\\text{{К}}$), нагревается медленнее и достигает той же температуры через **{delta_t:.2f} с** после того, как газ уже прогрелся до порога.\n\n")
            report.append(f"Таким образом, инерционность спринклера добавляет **{delta_t:.2f} с** задержки к моменту обнаружения пожара.\n")
        else:
            report.append("В ходе расчёта не удалось определить время срабатывания. Возможно, температура газов не достигает порогового значения на заданном временном интервале.\n")

        report.append("\n*Расчёт выполнен в соответствии с пунктами 7 и 8 Приложения 11 Методики МЧС №1140.*\n")
        return "\n".join(report)



# ============================================================================
# ВКЛАДКА 2: Расчёт для максимального теплового извещателя
# ============================================================================
class MaxThermoTabWidget(BaseCalcTab):
    """Вкладка расчёта для максимального теплового пожарного извещателя.
    Только численное решение ОДУ с моделью RTI-C."""

    def __init__(self):
        super().__init__()
        self._setup_ui()

    def _init_variables(self):
        super()._init_variables()
        # RTI-C параметры
        self.RTI = None
        self.C_param = 0.59  # Коэффициент теплопотерь, (м/с)^(1/2)

    # -----------------------------------------------------------------------
    # UI
    # -----------------------------------------------------------------------
    def _setup_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)

        # === Левая колонка: ввод ===
        left_widget = QWidget()
        left_layout = QFormLayout(left_widget)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(10)

        header_label = QLabel("Введите значения\nпеременных")
        header_label.setStyleSheet("font-size: 14px; font-weight: bold; color: #0284c7;")
        left_layout.addWidget(header_label)

        self._create_input_field(left_layout, "Fpom_input", "Fпом", "500",
                                "Площадь помещения с очагом пожара, м²")
        self._create_input_field(left_layout, "Hpom_input", "Hпом", "3",
                                "Высота помещения, м")
        self._create_input_field(left_layout, "HRR_input", "HRR", "13.800",
                                "Низшая теплота сгорания, МДж/кг")
        self._create_input_field(left_layout, "v_input", "v", "0.0055",
                                "Линейная скорость распространения пламени, м/с")
        self._create_input_field(left_layout, "psi_yd_input", "ψуд", "0.015",
                                "Удельная массовая скорость выгорания, кг/(с·м²)")
        self._create_input_field(left_layout, "Cs_input", "Cs", "0.1",
                                "Размер ячейки, м")
        self._create_input_field(left_layout, "L_input", "L", "9.015",
                                "Нормативное расстояние между извещателями, м (по умолч. √2·6.4)")
        self._create_input_field(left_layout, "epsilon_input", "ε", "0.85",
                                "Коэффициент облучённости")
        # БЕЗ dropdown "Головка"
        self._create_input_field(left_layout, "k_input", "k", "2",
                                "Коэффициент отношения поверхности горючей нагрузки к площади")
        self._create_input_field(left_layout, "Tu_0_input", "Tu₀", "38",
                                "Максимальная температура теплого периода года, °C")
        self._create_input_field(left_layout, "Tu_i_input", "Tuᵢ", "68",
                                "Критическая температура чувствительного элемента извещателя, °C")

        main_layout.addWidget(left_widget)

        # === Центральная колонка: график ===
        center_widget = QWidget()
        center_layout = QVBoxLayout(center_widget)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(10)

        main_heading = QLabel("Расчёт tпор для максимального теплового извещателя")
        main_heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_heading.setStyleSheet("font-size: 24px; font-weight: 100;")
        center_layout.addWidget(main_heading)

        self.plot_label = QLabel("График будет отображён здесь")
        self.plot_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.plot_label.setMinimumSize(800, 600)
        self.plot_label.setStyleSheet("border: 1px solid #cbd5e1; background-color: white;")
        center_layout.addWidget(self.plot_label)
        center_layout.addStretch(1)
        main_layout.addWidget(center_widget)

        # === Правая колонка: результаты ===
        right_widget = QWidget()
        right_layout = QFormLayout(right_widget)
        right_layout.setContentsMargins(10, 10, 10, 10)
        right_layout.setSpacing(10)

        result_heading = QLabel("Результаты")
        result_heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        result_heading.setStyleSheet("font-size: 14px; font-weight: bold; color: #0284c7;")
        right_layout.addWidget(result_heading)

        self._create_output_field(right_layout, "alpha_output", "α",
                                 "Коэффициент пропускания атмосферы")
        self._create_output_field(right_layout, "hu_output", "hᵤ",
                                 "Высота расположения чувствительного элемента извещателя, м")
        self._create_output_field(right_layout, "theta_output", "θ",
                                 "Угловой коэффициент теплового переноса")
        self._create_output_field(right_layout, "tmax_output", "t_max",
                                 "Время охвата пожаром всей поверхности, с")
        self._create_output_field(right_layout, "t_result_output", "tобн_инерц",
                                 "Время задержки, связанное с инерционностью извещателя, с")
        self._create_output_field(right_layout, "tT_result_output", "tпор",
                                 "Время достижения порогового значения срабатывания извещателя, с")

        # Настройки отчёта
        report_settings_label = QLabel("Настройки отчёта")
        report_settings_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        report_settings_label.setStyleSheet(
            "font-size: 14px; font-weight: bold; color: #0284c7; margin-top: 15px;")
        right_layout.addWidget(report_settings_label)

        self._create_input_field(right_layout, "dt_input", "Δt (шаг)", "10",
                                "Шаг дискретизации для отчёта, с", is_float=False)
        self._create_input_field(right_layout, "t_min_input", "t min", "0",
                                "Нижний предел интегрирования, с", is_float=False)
        self._create_input_field(right_layout, "t_max_input", "t max", "300",
                                "Верхний предел интегрирования, с", is_float=False)

        main_layout.addWidget(right_widget)

    # -----------------------------------------------------------------------
    # ОДУ: модель RTI-C
    # dTe/dt = (√u + C) / RTI · (Tg - Te)
    # -----------------------------------------------------------------------
    def sprinkler_sensor_temp(self, Tu, t, T_func):
        T = T_func(t)
        if T < self.Tu_0:
            return 0
        u = self.u_dynamic(T)
        return (np.sqrt(u) + self.C_param) / self.RTI * (T - Tu)

    # -----------------------------------------------------------------------
    # Подпись оси X
    # -----------------------------------------------------------------------
    def _get_xlabel(self):
        label = 'Время (с)'
        if self.critical_time_gas is not None and self.x_mark_dTu is not None:
            delta_t = self.x_mark_dTu - self.critical_time_gas
            tneh_f1 = f"{self.critical_time_gas:.2f} + ({self.x_mark_dTu:.2f} - {self.critical_time_gas:.2f}) + 0 + 60 = {self.critical_time_gas + delta_t + 60:.2f}"
            tneh_f2_f5 = f"{self.critical_time_gas:.2f} + ({self.x_mark_dTu:.2f} - {self.critical_time_gas:.2f}) + 0 + 30 = {self.critical_time_gas + delta_t + 30:.2f}"
            label += f'\nДля Ф1: tн.э. = {tneh_f1}\nДля Ф2-Ф5: tн.э. = {tneh_f2_f5}'
        return label

    # -----------------------------------------------------------------------
    # Расчёт – только численное решение ОДУ
    # -----------------------------------------------------------------------
    def calculate(self):
        try:
            # Парсинг входов
            self.Fpom = float(self.Fpom_input.text())
            self.Hpom = float(self.Hpom_input.text())
            self.HRR = float(self.HRR_input.text())
            self.v = float(self.v_input.text())
            self.psi_yd = float(self.psi_yd_input.text())
            self.Cs = float(self.Cs_input.text())
            self.L = float(self.L_input.text())
            self.epsilon = float(self.epsilon_input.text())
            self.k = float(self.k_input.text())
            self.Tu_0 = float(self.Tu_0_input.text())
            self.Tu_i = float(self.Tu_i_input.text())
            self.dt_report = int(float(self.dt_input.text()))
            self.t_min_default = int(float(self.t_min_input.text()))
            self.t_max_default = int(float(self.t_max_input.text()))

            if self.dt_report <= 0:
                raise ValueError("Шаг дискретизации должен быть положительным числом.")
            if not all(val > 0 for val in [self.Fpom, self.Hpom, self.HRR, self.v,
                                            self.psi_yd, self.Cs, self.L, self.epsilon,
                                            self.k, self.Tu_0, self.Tu_i]):
                raise ValueError("Все входные параметры должны быть положительными числами.")

            # Промежуточные параметры
            self.hu = self.Hpom - self.Cs
            if self.hu <= 0:
                raise ValueError("Высота извещателя (hu) должна быть положительной (Hpom > Cs).")

            self.theta = np.arctan(self.L / self.hu)
            self.tmax = np.sqrt((self.k * self.Fpom) / (np.pi * self.v**2))

            # Lambda-функции
            self.phi_func = lambda t: np.sqrt(1 + self.v**2 * t**2)
            self.beta_val = np.sqrt(1 + self.theta * (np.pi / 180))
            self.Delta_func = lambda t: np.arctan(self.phi_func(t)) * np.arctan(self.beta_val)
            self.q_func = lambda t: (self.HRR * self.psi_yd * np.pi * self.v**2 * t**2
                                     if t < self.tmax
                                     else self.HRR * self.psi_yd * np.pi * self.v**2 * self.tmax**2)

            self.d = np.sqrt((4 * self.Fpom) / np.pi)
            self.alpha = 10e-4 * np.exp(-7 * 10e-4 * (self.L - 0.5 * self.d))

            # RTI-C параметры
            K_avg = (1311 + 51.5 + 94.9) / 3 # ≈ 485.8 (м/с)^(1/2) # (1.311 + 0.515 + 0.949) / 3  # ≈ 0.925 (м/с)^(1/2)
            self.C_param = 0.59  # Коэффициент теплопотерь, (м/с)^(1/2)
            self.RTI = K_avg

            # Временная сетка
            self.time = np.linspace(0, self.tmax * 2, 100000)

            # Температура газов (корреляция Томаса-Хинкли)
            self.temperatures_gas = [
                self.Tu_0 + self.temperature_rise(self.heat_release_rate(t))
                for t in self.time]

            # Критическое время (газ/среда)
            self.critical_time_gas = next(
                (t for t, temp in zip(self.time, self.temperatures_gas) if temp >= self.Tu_i),
                None)

            # Решение ОДУ с RTI-C
            self.Tu_solution = odeint(
                self.sprinkler_sensor_temp, self.Tu_0, self.time,
                args=(self.gas_temperature,))

            # Время активации (извещатель)
            self.x_mark_dTu, self.y_mark_dTu = None, None
            for i in range(len(self.Tu_solution)):
                if self.Tu_solution[i, 0] >= self.Tu_i:
                    self.x_mark_dTu = self.time[i]
                    self.y_mark_dTu = self.Tu_solution[i, 0]
                    break

            # Вывод результатов
            self.hu_output.setText(f"{self.hu:.4f}")
            self.theta_output.setText(f"{self.theta:.4f}")
            self.tmax_output.setText(f"{self.tmax:.4f}")
            self.alpha_output.setText(f"{self.alpha:.7f}")
            self.t_result_output.setText(
                f"{self.x_mark_dTu:.2f}" if self.x_mark_dTu is not None else "N/A")
            self.tT_result_output.setText(
                f"{self.critical_time_gas:.2f}" if self.critical_time_gas is not None else "N/A")

            # Авто-установка верхнего предела
            activation_time = self.x_mark_dTu if self.x_mark_dTu is not None else self.critical_time_gas
            if activation_time is not None:
                self.t_max_auto = int(activation_time) + 1
                self.t_max_input.setText(f"{self.t_max_auto}")
            else:
                self.t_max_auto = self.t_max_default

            self.has_results = True
            self.generate_plot()
            return True

        except ValueError as ve:
            QMessageBox.warning(self, "Ошибка ввода",
                              f"Пожалуйста, введите допустимые положительные числа!\n{ve}")
            self.has_results = False
            return False
        except ZeroDivisionError:
            QMessageBox.warning(self, "Ошибка расчёта",
                              "Деление на ноль. Проверьте входные параметры.")
            self.has_results = False
            return False
        except Exception as e:
            QMessageBox.critical(self, "Критическая ошибка",
                               f"Произошла непредвиденная ошибка: {type(e).__name__}: {e}")
            self.has_results = False
            return False

    # -----------------------------------------------------------------------
    # Отчёт для максимального теплового извещателя
    # -----------------------------------------------------------------------
    def _generate_report_content(self, plot_filename):
        dt_max = float(self.dt_input.text())
        dt_min = 0.1
        t_max_report = float(self.t_max_input.text())
        t_min_report = float(self.t_min_input.text())
        activation_time = self.x_mark_dTu if self.x_mark_dTu is not None else None

        time_points = self._generate_adaptive_time_grid(
            t_min_report, t_max_report, activation_time, dt_max, dt_min)

        Tu_interp = []
        T_gas_interp = []
        Tu_current = self.Tu_0

        for i, t in enumerate(time_points):
            T_gas = self.gas_temperature(t)
            T_gas_interp.append(T_gas)
            if i == 0:
                Tu_interp.append(Tu_current)
            else:
                t_prev = time_points[i - 1]
                dt = t - t_prev
                t_span = np.linspace(t_prev, t, max(2, int(dt / 0.01) + 1))
                tu_sol = odeint(self.sprinkler_sensor_temp, Tu_current, t_span,
                               args=(self.gas_temperature,))
                Tu_current = tu_sol[-1, 0]
                Tu_interp.append(Tu_current)

        Tu_interp = np.array(Tu_interp)
        T_gas_interp = np.array(T_gas_interp)
        u_values = [self.u_dynamic(T) for T in T_gas_interp]
        dTu_dt_values = []
        for i, t in enumerate(time_points):
            T = T_gas_interp[i]
            Tu = Tu_interp[i]
            if T < self.Tu_0:
                dTu_dt = 0
            else:
                u = u_values[i]
                dTu_dt = (np.sqrt(u) + self.C_param) / self.RTI * (T - Tu)
            dTu_dt_values.append(dTu_dt)

        report = []

        # ===================================================================
        # ЗАГОЛОВОК
        # ===================================================================
        report.append("# **Расчёт времени срабатывания максимального теплового пожарного извещателя**\n")

        # ===================================================================
        # 1. ИСХОДНЫЕ ДАННЫЕ
        # ===================================================================
        report.append("**1. Исходные данные**\n")
        report.append("Расчёт выполняется на основе следующих входных параметров, характеризующих геометрию помещения, свойства горючей нагрузки и характеристики максимального теплового пожарного извещателя.\n")
        report.append("| **Параметр** | **Обозначение** | **Значение** | **Ед. изм.** |")
        report.append("|-----------|-------------|----------|----------|")
        report.append(f"| Площадь помещения с очагом пожара | $F_{{пом}}$ | {self.Fpom:.2f} | м² |")
        report.append(f"| Высота помещения | $H_{{пом}}$ | {self.Hpom:.2f} | м |")
        report.append(f"| Низшая теплота сгорания | $HRR$ | {self.HRR:.3f} | МДж/кг |")
        report.append(f"| Линейная скорость распространения пламени | $v$ | {self.v:.4f} | м/с |")
        report.append(f"| Удельная массовая скорость выгорания | $\\psi_{{уд}}$ | {self.psi_yd:.4f} | кг/(с·м²) |")
        report.append(f"| Размер ячейки извещателя | $C_s$ | {self.Cs:.2f} | м |")
        report.append(f"| Расстояние между извещателями | $L$ | {self.L:.2f} | м |")
        report.append(f"| Коэффициент облучённости | $\\varepsilon$ | {self.epsilon:.2f} | – |")
        report.append(f"| Коэффициент, характеризующий отношение поверхности горючей нагрузки к площади помещения | $k$ | {self.k:.0f} | – |")
        report.append(f"| Максимальная температура самого теплого периода года | $T_0$ | {self.Tu_0:.2f} | °C |")
        report.append(f"| Критическая температура срабатывания извещателя | $T_{{ui}}$ | {self.Tu_i:.2f} | °C |")
        report.append("")

        # ===================================================================
        # 2. РАСЧЁТНЫЕ ПАРАМЕТРЫ
        # ===================================================================
        report.append("## **2. Расчётные (производные) параметры**\n")
        report.append("На основе исходных данных вычисляются промежуточные величины, имеющие самостоятельный физический и геометрический смысл.\n")

        report.append("**2.1. Высота расположения извещателя**\n")
        report.append("Высота $h_u$ определяет вертикальную позицию термочувствительного элемента максимального теплового извещателя относительно уровня пола. Извещатель устанавливается не непосредственно на потолке, а на некотором расстоянии от него – это расстояние задаётся размером ячейки $C_s$. Таким образом, высота извещателя равна разности высоты помещения и размера ячейки:\n")
        report.append("$$")
        report.append(f"h_u = H_{{пом}} - C_s = {self.Hpom:.2f} - {self.Cs:.2f} = {self.hu:.4f} \\text{{ м}}")
        report.append("$$\n")
        report.append("Физический смысл параметра $h_u$ состоит в том, что он определяет высоту формирования теплового потока от продуктов горения, поднимающихся от очага пожара за счёт архимедовой (термогравитационной) силы. При увеличении высоты установки извещателя возрастает протяжённость пути газового потока, что ведёт к его более значительному охлаждению вследствие теплообмена с окружающим воздухом.\n")

        report.append("**2.2. Угловой коэффициент**\n")
        report.append("Угловой коэффициент $\\theta$ характеризует геометрическое соотношение между горизонтальным расстоянием до соседнего извещателя и высотой расположения. Он определяется как арктангенс отношения расстояния между извещателями к высоте:\n")
        report.append("$$")
        report.append(f"\\theta = \\arctan\\left(\\frac{{L}}{{h_u}}\\right) = \\arctan\\left(\\frac{{{self.L:.2f}}}{{{self.hu:.4f}}}\\right) = {self.theta:.6f} \\text{{ рад}} = {np.degrees(self.theta):.4f}°")
        report.append("$$\n")
        report.append("Геометрический смысл угла $\\theta$ заключается в задании направления от данного извещателя до соседнего в вертикальной плоскости. Этот угол влияет на угловую структуру теплового излучения и определяет, какая доля излучаемой энергии достигает чувствительного элемента.\n")

        report.append("**2.3. Время охвата пожара**\n")
        report.append("Время $t_{{max}}$ – это момент, когда фронт пламени достигает границ расчётной площади горючей нагрузки. До этого момента площадь горения растёт по закону круга $S = \\pi (vt)^2$, после – остаётся постоянной. Время охвата определяется из условия $\\pi (v t_{{max}})^2 = k \\cdot F_{{пом}}$:\n")
        report.append("$$")
        report.append(f"t_{{max}} = \\sqrt{{\\frac{{k \\cdot F_{{пом}}}}{{\\pi \\cdot v^2}}}} = \\sqrt{{\\frac{{{self.k:.2f} \\cdot {self.Fpom:.2f}}}{{\\pi \\cdot {self.v:.4f}^2}}}} = {self.tmax:.4f} \\text{{ с}}")
        report.append("$$\n")
        report.append("Ключевой момент, разделяющий фазу роста пожара и фазу стационарного горения состоит в том, что до момента $t_{{\max}}$ пожар развивается – мощность тепловыделения растёт квадратично со временем. После $t_{{\max}}$ вся доступная горючая нагрузка в помещении считается охваченной пламенем, и мощность пожара стабилизируется (выходит на квазистационарный режим). Это ключевой момент, разделяющий фазу роста пожара и фазу стационарного горения.\n")

        report.append("**2.4. Эквивалентный диаметр очага**\n")
        report.append("Эквивалентный диаметр $d$ – это диаметр круга, площадь которого равна площади помещения. Используется для расчёта коэффициента пропускания атмосферы:\n")
        report.append("$$")
        report.append(f"d = \\sqrt{{\\frac{{4 \\cdot F_{{пом}}}}{{\\pi}}}} = \\sqrt{{\\frac{{4 \\cdot {self.Fpom:.2f}}}{{\\pi}}}} = {self.d:.4f} \\text{{ м}}")
        report.append("$$\n")

        report.append("**2.5. Коэффициент пропускания атмосферы**\n")
        report.append("Коэффициент $\\alpha$ характеризует ослабление теплового излучения при прохождении через воздушную среду между очагом пожара и извещателем. Воздух не является абсолютно прозрачным для теплового излучения, в связи с чем часть энергии поглощается и рассеивается молекулами газов, взвешенными частицами сажи и аэрозолями. Ослабление описывается экспоненциальным законом:\n")
        report.append("$$")
        report.append(f"\\alpha = 10^{{-4}} \\cdot \\exp\\left(-7 \\cdot 10^{{-4}} \\cdot (L - 0.5 \\cdot d)\\right) = 10^{{-4}} \\cdot \\exp\\left(-7 \\cdot 10^{{-4}} \\cdot ({self.L:.2f} - 0.5 \\cdot {self.d:.4f})\\right) = {self.alpha:.7f}")
        report.append("$$\n")
        report.append("Коэффициент $\\alpha$ входит в экспоненту ослабления $e^{-\\alpha h_u}$, аналогично закону Бугера-Ламберта-Бера в оптике. Чем больше расстояние и чем выше запылённость среды, тем сильнее ослабляется излучение.\n")

        report.append("**2.6. Параметры модели RTI-C**\n")
        report.append("Модель RTI-C (Response Time Index with Conduction) расширяет классическую модель RTI, добавляя учёт теплопотерь от чувствительного элемента в корпус извещателя за счёт теплопроводности.\n\n")
        report.append("**Индекс инерционности RTI** – основная характеристика тепловой инерционности чувствительного элемента. Определяется экспериментально производителем и характеризует, насколько быстро датчик реагирует на изменение температуры окружающей среды. Для расчёта принято среднее значение:\n")
        report.append("$$")
        report.append(f"RTI = {self.RTI:.4f} \\text{{ }} (\\text{{м/с}})^{{1/2}}")
        report.append("$$\n")
        report.append(f"Индекс инерционности $RTI$ определяет скорость теплового отклика чувствительного элемента максимального теплового пожарного извещателя. Повышенное значение $RTI$ соответствует более медленному прогреву датчика при заданной разности температур между газовой средой и материалом чувствительного элемента. Данный параметр выступает в роли постоянной времени в динамической модели теплообмена и характеризует временную задержку реакции извещателя на изменение температуры окружающей среды.\n\n")
        report.append("**Коэффициент теплопотерь $C$** – ключевой параметр модели RTI-C, количественно описывающий отток тепла от нагревающегося элемента через корпус извещателя за счёт теплопроводности. Чем массивнее корпус и чем лучше тепловой контакт между чувствительным элементом и конструкцией извещателя, тем выше значение $C$ и тем медленнее нагревается датчик:\n")
        report.append("$$")
        report.append(f"C = {self.C_param:.4f} \\text{{ }} (\\text{{м/с}})^{{1/2}}")
        report.append("$$\n")
        report.append(f"Размерность $(\\text{{м/с}})^{{1/2}}$ выбрана для размерностной корректности уравнения теплового баланса. Значение $C = {self.C_param:.2f}$ (м/с)$^{{1/2}}$ получено из экспериментальных данных для стандартных тепловых пожарных извещателей.\n")

        # ===================================================================
        # 3. МАТЕМАТИЧЕСКАЯ МОДЕЛЬ
        # ===================================================================
        report.append("## **3. Математическая модель расчёта времени срабатывания максимального теплового пожарного извещателя с учётом тепловой инерционности**\n")
        report.append("Модель основана на системе взаимосвязанных уравнений, описывающих физику развития пожара, теплопередачу и срабатывание максимального теплового извещателя с учётом теплопроводности корпуса (модель RTI-C).\n")

        report.append("**3.1. Тепловая мощность пожара**\n")
        report.append("Тепловая мощность пожара $Q(t)$ – это количество тепловой энергии, выделяющейся в единицу времени. Она определяется произведением массовой скорости выгорания и теплоты сгорания. Массовая скорость выгорания, в свою очередь, равна произведению удельной массовой скорости $\\psi_{{уд}}$ на текущую площадь горения $S(t) = \\pi (vt)^2$:\n")
        report.append("$$")
        report.append(f"Q(t) = HRR \\cdot \\psi_{{уд}} \\cdot \\pi \\cdot v^2 \\cdot t^2 \\cdot n, \\quad t < t_{{max}}")
        report.append("$$\n")
        report.append("где $n = 0.93$ – коэффициент полноты сгорания, учитывающий, что не вся горючая нагрузка выгорает полностью. Этот коэффициент учитывает, что часть вещества может не прореагировать из-за недостатка кислорода, неполного перемешивания или других пожародинамических факторов.\n")
        report.append("После достижения $t_{{max}}$ мощность стабилизируется:\n")
        report.append("$$")
        report.append(f"Q(t) = HRR \\cdot \\psi_{{уд}} \\cdot \\pi \\cdot v^2 \\cdot t_{{max}}^2 \\cdot n, \\quad t \\geq t_{{max}}")
        report.append("$$\n")
        report.append(f"Размерность: $[HRR] = \\text{{МДж/кг}}$, $[\\psi_{{уд}}] = \\text{{кг/(с·м²)}}$, $[\\pi v^2 t^2] = \\text{{м²}}$.\n")
        report.append(f"Произведение: $\\text{{МДж/кг}} \\cdot \\text{{кг/(с·м²)}} \\cdot \\text{{м²}} = \\text{{МДж/с}} = \\text{{МВт}}$. Умножение на 1000 даёт кВт.\n")

        report.append("**3.2. Температура газовой среды под потолком (корреляция Томаса-Хинкли)**\n")
        report.append("Температура газов $T(t)$ под потолком помещения определяется с использованием эмпирической корреляции Томаса-Хинкли, которая связывает превышение температуры над фоновым уровнем с мощностью пожара и высотой помещения:\n")
        report.append("$$")
        report.append(r"T(t) = T_0 + 16.9 \cdot \frac{Q(t)^{2/3}}{h_u^{5/3}}")
        report.append("$$\n")
        report.append("При развитии очага горения продукты сгорания, нагретые до высокой температуры, поднимаются вверх под действием архимедовой силы и формируют конвективную колонну. Достигнув потолочного перекрытия, газовый поток растекается в горизонтальном направлении, образуя под потолком прогретый слой. Температурное состояние данного слоя определяется балансом между энергией, поступающей от очага, и интенсивностью теплообмена с окружающим пространством. Показатель степени $2/3$ при мощности $Q$ в числителе обусловлен турбулентным режимом конвективного течения, при котором рост энерговыделения сопровождается существенно более медленным повышением температуры. Эмпирический множитель $16.9$ получен из обработки экспериментальных данных для свободных конвективных струй. Показатель $5/3$ при высоте $h_u$ в знаменателе отражает закономерность геометрического расширения восходящего потока по мере удаления от источника тепловыделения.\n")

        report.append("**3.3. Скорость газового потока (архимедова модель)**\n")
        report.append("Скорость восходящего конвективного потока $u(t)$ определяется разностью плотностей горячего и холодного воздуха. Из уравнения состояния идеального газа $\\rho = p/(RT)$ следует, что при постоянном давлении плотность обратно пропорциональна абсолютной температуре. Разность плотностей создаёт подъёмную (архимедову) силу, которая ускоряет газ:\n")
        report.append("$$")
        report.append(r"u(t) = \sqrt{2 \cdot g \cdot h_u \cdot \frac{T(t) - T_0}{T_0 + 273.15}}")
        report.append("$$\n")
        report.append("Формула аналогична формуле Торричелли для скорости истечения жидкости из отверстия, но вместо разности давлений используется разность плотностей, обусловленная разностью температур. Ускорение свободного падения $g = 9.81$ м/с² – источник движущей силы конвекции.\n")
        report.append("Температура $T(t)$ в данной формуле подставляется в абсолютной шкале Кельвина путём прибавления $273.15$ к значению в градусах Цельсия, поскольку отношение температур в уравнении состояния идеального газа имеет физический смысл исключительно для абсолютной шкалы. В случае, когда $T \\leq T_0$, скорость восходящего потока принимается равной нулю ввиду отсутствия подъёмной силы и, как следствие, конвективного течения.\n")

        report.append("**3.4. Модель RTI-C – основное дифференциальное уравнение нагрева термочувствительного элемента извещателя**\n")
        report.append("Изменение температуры термочувствительного элемента максимального теплового извещателя $T_e(t)$ описывается модифицированным дифференциальным уравнением, учитывающим как конвективный нагрев от газового потока, так и теплопотери в корпус извещателя за счёт теплопроводности:\n")
        report.append("$$")
        report.append(r"\frac{dT_e}{dt} = \frac{\sqrt{u} + C}{RTI} \cdot (T_g - T_e)")
        report.append("$$\n")
        report.append("Физическое обоснование каждого множителя:\n\n")
        report.append("**Разность температур $(T_g - T_e)$** – движущая сила процесса теплопередачи: чем выше температура газа относительно температуры элемента, тем интенсивнее его нагрев. Данное соотношение является линейной аппроксимацией конвективного теплообмена, корректной при малых значениях числа Био.\n\n")
        report.append("**Сумма $\\sqrt{u} + C$** – обобщённый коэффициент теплопередачи. Слагаемое $\\sqrt{u}$ описывает конвективный нагрев от газового потока: коэффициент теплоотдачи при вынужденной конвекции пропорционален $\\sqrt{\\text{Re}}$, где $\\text{Re} \\sim u$ – критерий Рейнольдса. Следовательно, $\\alpha_{{\\text{{тепло}}}} \\sim \\sqrt{u}$, что отражает повышение интенсивности теплопередачи с ростом скорости обтекания чувствительного элемента горячими газами. Слагаемое $C$ описывает дополнительный «эффективный» коэффициент, учитывающий теплопотери в корпус извещателя за счёт теплопроводности. Физически это означает, что часть тепла, полученного элементом от газа, отводится через конструкцию извещателя в окружающую среду, что замедляет нагрев.\n\n")
        report.append("**Индекс инерционности RTI** – находится в знаменателе, поскольку возрастание тепловой инерции материала (определяемой теплоёмкостью, плотностью и геометрией чувствительного элемента) замедляет его нагрев.\n\n")
        report.append("В модель введено ограничение, согласно которому при $T_g < T_0$ производная $\\frac{{dT_e}}{{dt}}$ принимается равной нулю. Данное условие обеспечивает физическую корректность, поскольку в условиях пожара термочувствительный элемент не может охлаждаться ниже начальной температуры окружающей среды.\n")

        report.append("**3.5. Численный метод решения**\n")
        report.append("Дифференциальное уравнение интегрируется численно с применением метода обратных разностных формул (BDF – Backward Differentiation Formulas). Данный метод относится к классу неявных многошаговых схем и характеризуется следующими свойствами:\n\n")
        report.append("- Метод является A-устойчивым, что обеспечивает устойчивость при решении жёстких систем обыкновенных дифференциальных уравнений, особенно вблизи момента срабатывания извещателя, где производная $dT_e/dt$ претерпевает резкие изменения.\n")
        report.append("- Порядок точности метода адаптивный: порядок $k$ (от 1 до 5) автоматически выбирается на основе локальной оценки ошибки, обеспечивая оптимальное соотношение точности и вычислительных затрат.\n")
        report.append("- Шаг интегрирования адаптивный: шаг по времени уменьшается на участках с высокой скоростью изменения $dT_e/dt$ и увеличивается в квазистационарных режимах, что повышает эффективность расчёта.\n\n")
        report.append(f"Численное решение получено на временном интервале $[0; {t_max_report:.0f}]$ с автоматическим адаптивным шагом дискретизации в диапазоне от {dt_min} с до {dt_max} с.\n")

        # ===================================================================
        # 4. ЧИСЛЕННОЕ РЕШЕНИЕ
        # ===================================================================
        report.append("## 4. Численное решение уравнений\n")
        report.append(f"Ниже приведены детальные вычисления для каждой точки временной сетки. Шаг интегрирования $\\Delta t$ адаптируется автоматически: он уменьшается вблизи момента срабатывания извещателя для повышения точности и увеличивается на квазистационарных участках.\n")

        prev_t_report = t_min_report
        activated = False
        for i in range(len(time_points)):
            t = time_points[i]
            T = T_gas_interp[i]
            Tu = Tu_interp[i]
            u = u_values[i]
            dTu_dt = dTu_dt_values[i]
            dt_current = t - prev_t_report if i > 0 else 0
            prev_t_report = t

            # Проверяем срабатывание
            if Tu >= self.Tu_i and not activated:
                activated = True

            if activated:
                # Последняя точка – срабатывание, добавляем маркер и выходим
                report.append(f"### 4.{i+1}. Момент времени $t = {t:.2f}$ с (шаг $\\Delta t = {dt_current:.2f}$ с)\n")

                q_val = self.q_func(t)
                Q_val = self.heat_release_rate(t)
                report.append("Тепловая мощность пожара определяется по формуле\n")
                report.append("$$")
                report.append(f"Q({t:.2f}) = {self.HRR:.3f} \\cdot {self.psi_yd:.3f} \\cdot \\pi \\cdot {self.v:.4f}^2 \\cdot {t:.2f}^2 \\cdot 0.93 = {Q_val:.4f} \\text{{ кВт}}")
                report.append("$$\n")
                if t >= self.tmax:
                    report.append(f"Поскольку $t = {t:.2f} \\geq t_{{max}} = {self.tmax:.4f}$, мощность достигла максимального значения $Q_{{max}} = {self.heat_release_rate(self.tmax):.4f}$ кВт и далее не изменяется.\n\n")
                else:
                    report.append(f"Так как $t = {t:.2f} < t_{{max}} = {self.tmax:.4f}$, пожар находится в стадии роста мощности.\n\n")

                report.append("Температура газовой среды в слое дыма вычисляется по корреляции, учитывающей мощность пожара и высоту расположения извещателя:\n")
                report.append("$$")
                report.append(f"T({t:.2f}) = {self.Tu_0:.2f} + 16.9 \\cdot \\frac{{{Q_val:.4f}^{{2/3}}}}{{{self.hu:.4f}^{{5/3}}}} = {T:.4f} \\text{{ °C}}")
                report.append("$$\n")

                T_amb_K = self.Tu_0 + 273.15
                T_K = T + 273.15
                delta_T = T_K - T_amb_K
                report.append("Скорость конвективного газового потока, обтекающего термочувствительный элемент, определяется из условия равенства кинетической энергии подъёмной силе:\n")
                report.append("$$")
                if delta_T > 0:
                    report.append(f"u({t:.2f}) = \\sqrt{{2 \\cdot {self.g} \\cdot {self.hu:.4f} \\cdot \\frac{{{T:.4f} - {self.Tu_0:.2f}}}{{{T_amb_K:.2f}}}}} = \\sqrt{{{2 * self.g * self.hu * delta_T / T_amb_K:.6f}}} = {u:.4f} \\text{{ м/с}}")
                else:
                    report.append(f"u({t:.2f}) = 0 \\text{{ м/с}} \\quad (T \\leq T_0, \\text{{ нет конвекции}})")
                report.append("$$\n")

                report.append("Скорость нагрева термочувствительного элемента определяется моделью RTI-C: прямо пропорциональна разности температур газа и элемента, а также сумме корня из скорости потока и коэффициента теплопотерь, и обратно пропорциональна индексу инерционности:\n")
                report.append("$$")
                if T >= self.Tu_0:
                    report.append(f"\\frac{{dT_e}}{{dt}}\\bigg|_{{t={t:.2f}}} = \\frac{{\\sqrt{{{u:.4f}}} + {self.C_param:.4f}}}{{{self.RTI:.4f}}} \\cdot ({T:.4f} - {Tu:.4f}) = {dTu_dt:.6f} \\text{{ °C/с}}")
                else:
                    report.append(f"\\frac{{dT_e}}{{dt}}\\bigg|_{{t={t:.2f}}} = 0 \\text{{ °C/с}} \\quad (T < T_0)")
                report.append("$$\n")
                report.append(f"**✅ СРАБАТЫВАНИЕ** – температура термочувствительного элемента достигла порога $T_{{ui}} = {self.Tu_i:.2f}$ °C. Расчёт прекращён.\n")
                break

            report.append(f"### 4.{i+1}. Момент времени $t = {t:.2f}$ с (шаг $\\Delta t = {dt_current:.2f}$ с)\n")

            q_val = self.q_func(t)
            Q_val = self.heat_release_rate(t)
            report.append("Тепловая мощность пожара определяется по формуле\n")
            report.append("$$")
            report.append(f"Q({t:.2f}) = {self.HRR:.3f} \\cdot {self.psi_yd:.3f} \\cdot \\pi \\cdot {self.v:.4f}^2 \\cdot {t:.2f}^2 \\cdot 0.93 = {Q_val:.4f} \\text{{ кВт}}")
            report.append("$$\n")
            if t >= self.tmax:
                report.append(f"Поскольку $t = {t:.2f} \\geq t_{{max}} = {self.tmax:.4f}$, мощность достигла максимального значения $Q_{{max}} = {self.heat_release_rate(self.tmax):.4f}$ кВт и далее не изменяется.\n\n")
            else:
                report.append(f"Так как $t = {t:.2f} < t_{{max}} = {self.tmax:.4f}$, пожар находится в стадии роста мощности.\n\n")

            report.append("Температура газовой среды в слое дыма вычисляется по корреляции, учитывающей мощность пожара и высоту расположения извещателя:\n")
            report.append("$$")
            report.append(f"T({t:.2f}) = {self.Tu_0:.2f} + 16.9 \\cdot \\frac{{{Q_val:.4f}^{{2/3}}}}{{{self.hu:.4f}^{{5/3}}}} = {T:.4f} \\text{{ °C}}")
            report.append("$$\n")

            T_amb_K = self.Tu_0 + 273.15
            T_K = T + 273.15
            delta_T = T_K - T_amb_K
            report.append("Скорость конвективного газового потока, обтекающего термочувствительный элемент, определяется из условия равенства кинетической энергии подъёмной силе:\n")
            report.append("$$")
            if delta_T > 0:
                report.append(f"u({t:.2f}) = \\sqrt{{2 \\cdot {self.g} \\cdot {self.hu:.4f} \\cdot \\frac{{{T:.4f} - {self.Tu_0:.2f}}}{{{T_amb_K:.2f}}}}} = \\sqrt{{{2 * self.g * self.hu * delta_T / T_amb_K:.6f}}} = {u:.4f} \\text{{ м/с}}")
            else:
                report.append(f"u({t:.2f}) = 0 \\text{{ м/с}} \\quad (T \\leq T_0, \\text{{ нет конвекции}})")
            report.append("$$\n")

            report.append("Скорость нагрева термочувствительного элемента определяется моделью RTI-C: прямо пропорциональна разности температур газа и элемента, а также сумме корня из скорости потока и коэффициента теплопотерь, и обратно пропорциональна индексу инерционности:\n")
            report.append("$$")
            if T >= self.Tu_0:
                report.append(f"\\frac{{dT_e}}{{dt}}\\bigg|_{{t={t:.2f}}} = \\frac{{\\sqrt{{{u:.4f}}} + {self.C_param:.4f}}}{{{self.RTI:.4f}}} \\cdot ({T:.4f} - {Tu:.4f}) = {dTu_dt:.6f} \\text{{ °C/с}}")
            else:
                report.append(f"\\frac{{dT_e}}{{dt}}\\bigg|_{{t={t:.2f}}} = 0 \\text{{ °C/с}} \\quad (T < T_0)")
            report.append("$$\n")

        # ===================================================================
        # 5. ТАБЛИЦА РЕЗУЛЬТАТОВ
        # ===================================================================
        report.append("## **5. Сводная таблица результатов**\n")
        report.append("| **Время, с** | **Шаг $\\Delta t$, с** | **$T$ газов, °C** | **$T_e$ извещателя, °C** | **$u$, м/с** | **$dT_e/dt$, °C/с** | **Статус** |")
        report.append("|----------|-----------|-------------|-------------------|---------|--------------|--------|")

        prev_t = t_min_report
        activated_in_table = False
        for i, t in enumerate(time_points):
            T = T_gas_interp[i]
            Tu = Tu_interp[i]
            u = u_values[i]
            dTu_dt = dTu_dt_values[i]
            dt_current = t - prev_t if i > 0 else 0
            prev_t = t

            if Tu >= self.Tu_i and not activated_in_table:
                status = "✅ СРАБАТЫВАНИЕ"
                activated_in_table = True
                report.append(f"| {t:.2f} | {dt_current:.2f} | {T:.4f} | {Tu:.4f} | {u:.4f} | {dTu_dt:.6f} | {status} |")
                break
            elif T >= self.Tu_i:
                status = "⚠️ $T > T_{{ui}}$"
            else:
                status = ""

            report.append(f"| {t:.2f} | {dt_current:.2f} | {T:.4f} | {Tu:.4f} | {u:.4f} | {dTu_dt:.6f} | {status} |")

        report.append("")

        # ===================================================================
        # 6. РЕЗУЛЬТАТЫ РАСЧЕТА
        # ===================================================================
        report.append("## 6. Результаты расчета\n")

        # Формирование строк с проверкой на None
        tpor_str = f"{self.critical_time_gas:.2f}" if self.critical_time_gas is not None else "N/A"
        tiner_str = f"{self.x_mark_dTu:.2f}" if self.x_mark_dTu is not None else "N/A"

        # Полное время срабатывания: t_сраб = t_пор + (t_инерц - t_пор)
        if self.x_mark_dTu is not None and self.critical_time_gas is not None:
            delta_t = self.x_mark_dTu - self.critical_time_gas
            total_str = f"{self.critical_time_gas:.2f} + ({self.x_mark_dTu:.2f} - {self.critical_time_gas:.2f})"
        elif self.x_mark_dTu is not None:
            total_str = f"{self.x_mark_dTu:.2f}"
        else:
            total_str = "N/A"

        report.append(f"**Время достижения газовой средой пороговой температуры** $T_{{ui}} = {self.Tu_i:.2f}$ °C: $t_{{пор}} = {tpor_str}$ с\n")
        report.append(f"**Время прогрева термочувствительного элемента** от $T_0 = {self.Tu_0:.2f}$ °C до $T_{{ui}}$: $t_{{инерц}} = {tiner_str}$ с\n")
        report.append(f"**Полное время срабатывания извещателя** $t_{{сраб}} = {total_str} = {self.x_mark_dTu:.2f}$ с\n\n")

        report.append("Согласно пункту 8 Приложения 11 Методики МЧС №1140, расчётное время срабатывания автоматической установки пожаротушения определяется как\n")
        report.append("$$")
        report.append(r"t_{АУПТ} = t_{пор} + t_{инерц}^{АУПТ} + t_{задерж}^{АУПТ}")
        report.append("$$\n")

        if self.critical_time_gas is not None and self.x_mark_dTu is not None:
            delta_t = self.x_mark_dTu - self.critical_time_gas
            report.append("Подставляя результаты численного расчёта:\n")
            report.append("$$")
            report.append(
                f"t_{{АУПТ}} = {self.critical_time_gas:.2f} + ({self.x_mark_dTu:.2f} - {self.critical_time_gas:.2f}) + 0 = {self.x_mark_dTu:.2f} \\text{{ с}}")
            report.append("$$\n")
            report.append(
                f"Процесс срабатывания максимального теплового извещателя развивается следующим образом. С момента возникновения "
                f"очага пожара температура газового слоя под перекрытием монотонно возрастает и достигает "
                f"порогового значения $T_{{ui}} = {self.Tu_i:.2f}$ °C через $t_{{пор}} = {self.critical_time_gas:.2f}$ с. "
                f"Начиная с этого момента термочувствительный элемент извещателя находится в среде с температурой "
                f"не ниже порога срабатывания. Тепловая инерционность чувствительного элемента, характеризуемая индексом "
                f"$RTI = {self.RTI:.4f}$ (м/с)$^{{1/2}}$, и теплопотери в корпус извещателя, описываемые коэффициентом "
                f"$C = {self.C_param:.4f}$ (м/с)$^{{1/2}}$, обуславливают отставание "
                f"температуры элемента от температуры окружающего газа. Дополнительное время, необходимое для нагрева "
                f"чувствительного элемента от температуры $T_e(t_{{пор}})$ до $T_{{ui}}$, "
                f"определяется разностью между временем достижения элементом пороговой температуры и моментом, когда этой же температуры достиг газ:\n")
            report.append("$$")
            report.append(
                f"\\Delta t_{{нагрева}} = t_{{инерц}} - t_{{пор}} = {self.x_mark_dTu:.2f} - {self.critical_time_gas:.2f} "
                f"= {delta_t:.2f} \\text{{ с}}")
            report.append("$$\n")
            report.append(
                f"Полное время срабатывания автоматической установки пожаротушения складывается из времени прогрева "
                f"газовой среды до порога и дополнительного времени нагрева термочувствительного элемента:\n")
            report.append("$$")
            report.append(
                f"t_{{АУПТ}} = t_{{пор}} + \\Delta t_{{нагрева}} + t_{{задерж}}^{{АУПТ}} = {self.critical_time_gas:.2f} + {delta_t:.2f} + 0 "
                f"= {self.x_mark_dTu:.2f} \\text{{ с}}")
            report.append("$$\n")
            report.append("С учётом технологической задержки на срабатывание для различных уровней обеспечения:\n")
            report.append("$$")
            tneh_f1 = self.critical_time_gas + delta_t + 60
            tneh_f2_f5 = self.critical_time_gas + delta_t + 30
            report.append(
                f"t_{{н.э.}}^{{Ф1}} = t_{{АУПТ}} + 60 = {self.x_mark_dTu:.2f} + 60 = {tneh_f1:.2f} \\text{{ с}}")
            report.append("$$\n")
            report.append("$$")
            report.append(
                f"t_{{н.э.}}^{{Ф2-Ф5}} = t_{{АУПТ}} + 30 = {self.x_mark_dTu:.2f} + 30 = {tneh_f2_f5:.2f} \\text{{ с}}")
            report.append("$$\n")
        else:
            report.append("Не удалось определить время срабатывания. Температура газовой среды не достигает "
                          f"порогового значения $T_{{ui}} = {self.Tu_i:.2f}$ °C на заданном временном интервале.\n")

        report.append(f"Технологическая задержка для максимальных тепловых извещателей отсутствует ($t_{{\\text{{задерж}}}}^{{\\text{{АУПТ}}}} = 0$).\n")

        # ===================================================================
        # 7. ГРАФИК
        # ===================================================================
        if plot_filename is not None:
            report.append("## **7. График прогрева**\n")
            report.append(f"![]({plot_filename})\n")
            report.append(f"*Рисунок 1 – Зависимость температуры термочувствительного элемента извещателя $T_e(t)$ и температуры газовой среды $T(t)$ от времени. Чёрная кривая – нагрев извещателя (левая ось), красная кривая – температура газов (правая ось). Горизонтальные линии – порог срабатывания $T_{{ui}} = {self.Tu_i:.2f}$°C.*\n")

        # ===================================================================
        # 8. ВЫВОД
        # ===================================================================
        report.append("## **8. Вывод**\n")
        if self.critical_time_gas and self.x_mark_dTu:
            delta_t = self.x_mark_dTu - self.critical_time_gas
            report.append(f"На основании проведённого численного решения дифференциального уравнения теплопередачи с использованием модели RTI-C установлено, что время срабатывания максимального теплового пожарного извещателя составляет **{self.x_mark_dTu:.2f} с**.\n\n")
            report.append(f"Температура газов под потолком достигает порогового значения $T_{{ui}} = {self.Tu_i:.2f}$°C через **{self.critical_time_gas:.2f} с** от начала пожара. Однако термочувствительный элемент извещателя, обладая тепловой инерцией ($RTI = {self.RTI:.4f}$ (м/с)$^{{1/2}}$) и теплопотерями в корпус ($C = {self.C_param:.4f}$ (м/с)$^{{1/2}}$), нагревается медленнее и достигает той же температуры через **{delta_t:.2f} с** после того, как газ уже прогрелся до порога.\n\n")
            report.append(f"Таким образом, инерционность извещателя с учётом теплопроводности корпуса добавляет **{delta_t:.2f} с** задержки к моменту обнаружения пожара.\n")
        else:
            report.append("В ходе расчёта не удалось определить время срабатывания. Возможно, температура газов не достигает порогового значения на заданном временном интервале.\n")

        report.append("\n*Расчёт выполнен в соответствии с пунктами 3 и 5 Приложения 11 Методики МЧС №1140.*\n")
        return "\n".join(report)


# ============================================================================
# ВКЛАДКА 3: Расчёт для дифференциального теплового пожарного извещателя
# ============================================================================
class DiffThermoTabWidget(BaseCalcTab):
    """Вкладка расчёта для дифференциального теплового пожарного извещателя.
    Срабатывание по скорости прогрева: dTu/dt > R_thr (°C/мин).
    ОДУ — модель RTI-C (та же, что для максимального), но условие остановки иное."""

    def __init__(self):
        super().__init__()
        self._setup_ui()

    def _init_variables(self):
        super()._init_variables()
        # RTI-C параметры
        self.RTI = None
        self.C_param = 0.59  # Коэффициент теплопотерь, (м/с)^(1/2)
        # Дифференциальный порог
        self.R_thr = None  # Критическая скорость прогрева, °C/с (конвертируется из °C/мин)
        self.Tdi_input = None  # Поле ввода в °C/мин
        # Производная температуры газов
        self.dTg_dt_values = None
        self.t_gas_thr = None  # Момент превышения порога газом

    # -----------------------------------------------------------------------
    # UI
    # -----------------------------------------------------------------------
    def _setup_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)

        # === Левая колонка: ввод ===
        left_widget = QWidget()
        left_layout = QFormLayout(left_widget)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(10)

        header_label = QLabel("Введите значения\nпеременных")
        header_label.setStyleSheet("font-size: 14px; font-weight: bold; color: #0284c7;")
        left_layout.addWidget(header_label)

        self._create_input_field(left_layout, "Fpom_input", "Fпом", "500",
                                "Площадь помещения с очагом пожара, м²")
        self._create_input_field(left_layout, "Hpom_input", "Hпом", "3",
                                "Высота помещения, м")
        self._create_input_field(left_layout, "HRR_input", "HRR", "13.800",
                                "Низшая теплота сгорания, МДж/кг")
        self._create_input_field(left_layout, "v_input", "v", "0.0055",
                                "Линейная скорость распространения пламени, м/с")
        self._create_input_field(left_layout, "psi_yd_input", "ψуд", "0.015",
                                "Удельная массовая скорость выгорания, кг/(с·м²)")
        self._create_input_field(left_layout, "Cs_input", "Cs", "0.1",
                                "Размер ячейки, м")
        self._create_input_field(left_layout, "L_input", "L", "9.015",
                                "Нормативное расстояние между извещателями, м (по умолч. √2·6.4)")
        self._create_input_field(left_layout, "epsilon_input", "ε", "0.85",
                                "Коэффициент облучённости")
        self._create_input_field(left_layout, "k_input", "k", "2",
                                "Коэффициент отношения поверхности горючей нагрузки к площади")
        self._create_input_field(left_layout, "Tu_0_input", "Tu₀", "38",
                                "Максимальная температура теплого периода года, °C")
        # Вместо Tuᵢ — Tdi (критическая скорость прогрева, °C/мин)
        self._create_input_field(left_layout, "Tdi_input", "T<sub>di</sub>", "10",
                                "Критическая скорость прогрева дифференциального теплового извещателя, °C/мин")


        main_layout.addWidget(left_widget)

        # === Центральная колонка: график ===
        center_widget = QWidget()
        center_layout = QVBoxLayout(center_widget)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(10)

        main_heading = QLabel("Расчёт tпор для дифференциального теплового извещателя")
        main_heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_heading.setStyleSheet("font-size: 24px; font-weight: 100;")
        center_layout.addWidget(main_heading)

        self.plot_label = QLabel("График будет отображён здесь")
        self.plot_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.plot_label.setMinimumSize(800, 600)
        self.plot_label.setStyleSheet("border: 1px solid #cbd5e1; background-color: white;")
        center_layout.addWidget(self.plot_label)
        center_layout.addStretch(1)
        main_layout.addWidget(center_widget)

        # === Правая колонка: результаты ===
        right_widget = QWidget()
        right_layout = QFormLayout(right_widget)
        right_layout.setContentsMargins(10, 10, 10, 10)
        right_layout.setSpacing(10)

        result_heading = QLabel("Результаты")
        result_heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        result_heading.setStyleSheet("font-size: 14px; font-weight: bold; color: #0284c7;")
        right_layout.addWidget(result_heading)

        self._create_output_field(right_layout, "alpha_output", "α",
                                 "Коэффициент пропускания атмосферы")
        self._create_output_field(right_layout, "hu_output", "hᵤ",
                                 "Высота расположения чувствительного элемента извещателя, м")
        self._create_output_field(right_layout, "theta_output", "θ",
                                 "Угловой коэффициент теплового переноса")
        self._create_output_field(right_layout, "tmax_output", "t_max",
                                 "Время охвата пожаром всей поверхности, с")
        self._create_output_field(right_layout, "t_result_output", "tобн_инерц",
                                 "Полное время срабатывания дифф. извещателя, с")
        self._create_output_field(right_layout, "tT_result_output", "tпор",
                                 "Время достижения пороговой скорости прогрева, с")

        # Настройки отчёта
        report_settings_label = QLabel("Настройки отчёта")
        report_settings_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        report_settings_label.setStyleSheet(
            "font-size: 14px; font-weight: bold; color: #0284c7; margin-top: 15px;")
        right_layout.addWidget(report_settings_label)

        self._create_input_field(right_layout, "dt_input", "Δt (шаг)", "10",
                                "Шаг дискретизации для отчёта, с", is_float=False)
        self._create_input_field(right_layout, "t_min_input", "t min", "0",
                                "Нижний предел интегрирования, с", is_float=False)
        self._create_input_field(right_layout, "t_max_input", "t max", "300",
                                "Верхний предел интегрирования, с", is_float=False)

        main_layout.addWidget(right_widget)

    # -----------------------------------------------------------------------
    # ОДУ: модель RTI-C (та же, что для максимального)
    # dTe/dt = (√u + C) / RTI · (Tg - Te)
    # -----------------------------------------------------------------------
    def sprinkler_sensor_temp(self, Tu, t, T_func):
        T = T_func(t)
        if T < self.Tu_0:
            return 0
        u = self.u_dynamic(T)
        return (np.sqrt(u) + self.C_param) / self.RTI * (T - Tu)

    # -----------------------------------------------------------------------
    # Аналитическая производная температуры газов по времени, °C/с
    # T_gas(t) = T0 + 16.9 * Q(t)^(2/3) / hu^(5/3)
    # dTg/dt = 16.9 * (2/3) * Q^(-1/3) * dQ/dt / hu^(5/3)
    # Q(t) = HRR * psi_yd * pi * v^2 * t^2 * 1000 * 0.93  (кВт)
    # dQ/dt = 2 * HRR * psi_yd * pi * v^2 * t * 1000 * 0.93
    # -----------------------------------------------------------------------
    def dTg_dt_analytic(self, t):
        """Аналитическая производная температуры газов по времени, °C/с."""
        if t <= 0:
            return 0.0
        Q = self.heat_release_rate(t)  # кВт (уже с *1000*0.93)
        if Q < 1e-6:  # если мощность меньше 1 Вт — производная нулевая
            return 0.0
        # dQ/dt (с теми же множителями, что и в heat_release_rate)
        if t < self.tmax:
            dQdt = 2 * self.HRR * self.psi_yd * np.pi * self.v**2 * t * 1000 * 0.93
        else:
            dQdt = 0.0
        # dTg/dt = 16.9 * (2/3) * Q^{-1/3} * dQ/dt / hu^{5/3}
        dTdt = 16.9 * (2.0 / 3.0) * (Q ** (-1.0 / 3.0)) * dQdt / (self.hu ** (5.0 / 3.0))
        return max(dTdt, 0.0)

    # -----------------------------------------------------------------------
    # Подпись оси X — для дифф. извещателя
    # -----------------------------------------------------------------------
    def _get_xlabel(self):
        label = 'Время (с)'
        if self.t_inerc_diff is not None and self.t_por_diff is not None:
            delta_inerc = self.t_inerc_diff - self.t_por_diff
            tneh_f1 = f"{self.t_por_diff:.2f} + ({self.t_inerc_diff:.2f} - {self.t_por_diff:.2f}) + 0 + 60 = {self.t_inerc_diff + 60:.2f}"
            tneh_f2_f5 = f"{self.t_por_diff:.2f} + ({self.t_inerc_diff:.2f} - {self.t_por_diff:.2f}) + 0 + 30 = {self.t_inerc_diff + 30:.2f}"
            label += f'\nДля Ф1: tн.э. = {tneh_f1}\nДля Ф2-Ф5: tн.э. = {tneh_f2_f5}'
        elif self.t_inerc_diff is not None:
            tneh_f1 = f"{self.t_inerc_diff:.2f} + 0 + 60 = {self.t_inerc_diff + 60:.2f}"
            tneh_f2_f5 = f"{self.t_inerc_diff:.2f} + 0 + 30 = {self.t_inerc_diff + 30:.2f}"
            label += f'\nДля Ф1: tн.э. = {tneh_f1}\nДля Ф2-Ф5: tн.э. = {tneh_f2_f5}'
        return label

    # -----------------------------------------------------------------------
    # Переопределение графика: левая ось — dTu/dt (°C/мин), правая — T_gas (°C)
    # -----------------------------------------------------------------------
    def _create_plot_figure(self):
        """Создать figure с графиком для дифференциального извещателя."""
        if self.time is None or len(self.time) == 0:
            return None

        # Определяем время отсечки — ориентируемся на t_inerc_diff (основной результат)
        if self.t_inerc_diff is not None:
            max_time_val = self.t_inerc_diff * 1.3  # 30% запас за точкой срабатывания
        else:
            max_time_val = self.tmax

        # Но не меньше t_gas_thr (если он есть и больше)
        if self.t_gas_thr is not None:
            max_time_val = max(max_time_val, self.t_gas_thr * 1.3)

        # И не больше tmax (чтобы не выходить за пределы моделирования)
        max_time_val = min(max_time_val, self.tmax * 1.1)

        buffer_time = max(10, max_time_val * 0.1)
        cut_time = max_time_val + buffer_time

        cut_index = np.searchsorted(self.time, cut_time)
        if cut_index == 0:
            cut_index = 1
        if cut_index > len(self.time):
            cut_index = len(self.time)

        time_cut = self.time[:cut_index]
        temperatures_gas_cut = np.nan_to_num(self.temperatures_gas[:cut_index], nan=self.Tu_0, posinf=0.0, neginf=0.0)
        dTu_dt_cut = np.nan_to_num(self.dTu_dt_values[:cut_index], nan=0.0, posinf=0.0, neginf=0.0)
        dTg_dt_cut = np.nan_to_num(self.dTg_dt_values[:cut_index], nan=0.0, posinf=0.0, neginf=0.0)

        fig, ax1 = plt.subplots(figsize=(10, 6))

        # === Левая ось: скорость прогрева (°C/мин) ===
        ax1.set_ylabel('Скорость прогрева [°C/мин]', color='black')

        # Кривая dTg/dt (газ/среда) — пунктиром
        dTg_dt_min = [v * 60 for v in dTg_dt_cut]
        ax1.plot(time_cut, dTg_dt_min, label="dTg/dt (газ/среда)", color='green', linewidth=2, linestyle='--')

        # Кривая dTu/dt (элемент) — сплошной
        dTu_dt_min = [v * 60 for v in dTu_dt_cut]
        ax1.plot(time_cut, dTu_dt_min, label="dTu/dt (элемент)", color='black', linewidth=3, linestyle='-')

        # Горизонтальная линия порога Tdi (°C/мин)
        Tdi_per_min = self.R_thr * 60  # °C/с → °C/мин
        ax1.axhline(y=Tdi_per_min, color='blue', linestyle='--', lw=1,
                    label=f'Порог Tdi = {Tdi_per_min:.2f} °C/мин', alpha=0.7)

        # Маркер: момент превышения порога ГАЗОМ (t_por)
        if self.x_mark_dTg is not None and self.y_mark_dTg is not None:
            y_mark_dTg_min = self.y_mark_dTg * 60
            ax1.scatter(self.x_mark_dTg, y_mark_dTg_min, color='green', marker='s', s=150, zorder=5,
                       label=f"tпор (газ/среда) = {self.x_mark_dTg:.2f} с")

        # Маркер: момент превышения порога ЭЛЕМЕНТОМ (tобн_инерц)
        if self.x_mark_dTu is not None and self.y_mark_dTu is not None:
            y_mark_min = self.y_mark_dTu * 60  # °C/с → °C/мин
            ax1.scatter(self.x_mark_dTu, y_mark_min, color='blue', marker='o', s=150, zorder=5,
                       label=f"tобн_инерц (элемент) = {self.x_mark_dTu:.2f} с")

        # Масштаб левой Y-оси: адаптированный — учитывает максимум обеих кривых и порог
        max_rate = max(max(dTg_dt_min) if dTg_dt_min else 0,
                       max(dTu_dt_min) if dTu_dt_min else 0,
                       Tdi_per_min)
        ax1.set_ylim(0, max_rate * 1.15)

        ax1.tick_params(axis='y', labelcolor='black')
        ax1.tick_params(axis='x', colors='black')

        # === Правая ось: температура газов (°C) ===
        ax2 = ax1.twinx()
        ax2.set_ylabel('Температура газов (T) [°C]', color='red')
        ax2.plot(time_cut, temperatures_gas_cut, color='red', linewidth=2, label="Температура газов")

        # Красный крест = T_gas в момент tобн_инерц
        if self.t_inerc_diff is not None:
            T_gas_at_activation = self.gas_temperature(self.t_inerc_diff)
            ax2.axhline(y=T_gas_at_activation, color='red', linestyle=':', lw=1,
                       label=f"T = {T_gas_at_activation:.1f} °C при tобн_инерц", alpha=0.7)
            ax2.scatter(self.t_inerc_diff, T_gas_at_activation, color='red', marker='x', s=150, zorder=5,
                       label=f"tобн_инерц = {self.t_inerc_diff:.2f} с")
            # Масштаб правой оси: от T0 до T_gas(t_inerc_diff) × 1.25
            ax2.set_ylim(self.Tu_0, T_gas_at_activation * 1.25)

        # T_gas в момент tпор (газовый порог)
        if self.t_gas_thr is not None:
            T_gas_at_thr = self.gas_temperature(self.t_gas_thr)
            ax2.axhline(y=T_gas_at_thr, color='green', linestyle=':', lw=1,
                       label=f"T = {T_gas_at_thr:.1f} °C при tпор", alpha=0.7)

        ax2.tick_params(axis='y', labelcolor='red')

        # Подпись оси X
        ax1.set_xlabel(self._get_xlabel(), color='black')

        # Рамки осей
        for spine in ax1.spines.values():
            spine.set_edgecolor('black')
        for spine in ax2.spines.values():
            spine.set_edgecolor('black')

        # Заголовок
        fig.suptitle("График скорости прогрева термочувствительного элемента до порога срабатывания (T$_{di}$)",
                    color='black', y=0.95)

        # Легенда
        lines, labels = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        legend = ax1.legend(lines + lines2, labels + labels2, loc='upper left',
                           labelcolor='black', prop={'size': 9})
        plt.setp(legend.get_texts(), color='black')

        ax1.grid(True)
        return fig

    # -----------------------------------------------------------------------
    # Расчёт – ОДУ RTI-C, условие срабатывания: dTu/dt > R_thr
    # -----------------------------------------------------------------------
    def calculate(self):
        try:
            # Парсинг входов
            self.Fpom = float(self.Fpom_input.text())
            self.Hpom = float(self.Hpom_input.text())
            self.HRR = float(self.HRR_input.text())
            self.v = float(self.v_input.text())
            self.psi_yd = float(self.psi_yd_input.text())
            self.Cs = float(self.Cs_input.text())
            self.L = float(self.L_input.text())
            self.epsilon = float(self.epsilon_input.text())
            self.k = float(self.k_input.text())
            self.Tu_0 = float(self.Tu_0_input.text())
            Tdi_per_min = float(self.Tdi_input.text())  # °C/мин
            self.dt_report = int(float(self.dt_input.text()))
            self.t_min_default = int(float(self.t_min_input.text()))
            self.t_max_default = int(float(self.t_max_input.text()))

            # Конвертация Tdi из °C/мин в °C/с для расчёта
            self.R_thr = Tdi_per_min / 60.0

            if self.dt_report <= 0:
                raise ValueError("Шаг дискретизации должен быть положительным числом.")
            if not all(val > 0 for val in [self.Fpom, self.Hpom, self.HRR, self.v,
                                            self.psi_yd, self.Cs, self.L, self.epsilon,
                                            self.k, self.Tu_0, Tdi_per_min]):
                raise ValueError("Все входные параметры должны быть положительными числами.")

            # Промежуточные параметры
            self.hu = self.Hpom - self.Cs
            if self.hu <= 0:
                raise ValueError("Высота извещателя (hu) должна быть положительной (Hpom > Cs).")

            self.theta = np.arctan(self.L / self.hu)
            self.tmax = np.sqrt((self.k * self.Fpom) / (np.pi * self.v**2))

            # Lambda-функции
            self.phi_func = lambda t: np.sqrt(1 + self.v**2 * t**2)
            self.beta_val = np.sqrt(1 + self.theta * (np.pi / 180))
            self.Delta_func = lambda t: np.arctan(self.phi_func(t)) * np.arctan(self.beta_val)
            self.q_func = lambda t: (self.HRR * self.psi_yd * np.pi * self.v**2 * t**2
                                     if t < self.tmax
                                     else self.HRR * self.psi_yd * np.pi * self.v**2 * self.tmax**2)

            self.d = np.sqrt((4 * self.Fpom) / np.pi)
            self.alpha = 10e-4 * np.exp(-7 * 10e-4 * (self.L - 0.5 * self.d))

            # RTI-C параметры
            K_avg = (1311 + 51.5 + 94.9) / 3  # ≈ 485.8 (м/с)^(1/2)
            self.C_param = 0.59  # Коэффициент теплопотерь, (м/с)^(1/2)
            self.RTI = K_avg

            # Временная сетка
            self.time = np.linspace(0, self.tmax * 2, 100000)

            # Температура газов (корреляция Томаса-Хинкли)
            self.temperatures_gas = [
                self.Tu_0 + self.temperature_rise(self.heat_release_rate(t))
                for t in self.time]

            # Решение ОДУ с RTI-C
            self.Tu_solution = odeint(
                self.sprinkler_sensor_temp, self.Tu_0, self.time,
                args=(self.gas_temperature,))

            # Вычисляем dTu/dt для всех точек (скорость прогрева элемента по RTI-C)
            self.dTu_dt_values = []
            for i in range(len(self.time)):
                T = self.temperatures_gas[i]
                Tu = self.Tu_solution[i, 0]
                if T < self.Tu_0:
                    dTu_dt = 0
                else:
                    u = self.u_dynamic(T)
                    dTu_dt = (np.sqrt(u) + self.C_param) / self.RTI * (T - Tu)
                self.dTu_dt_values.append(dTu_dt)

            # Вычисляем dTg/dt — аналитическую производную температуры газов
            # (вместо np.gradient для избежания численных артефактов в начале)
            self.dTg_dt_values = [self.dTg_dt_analytic(t) for t in self.time]

            # t_gas_thr — момент, когда скорость нагрева ГАЗА достигает порога R_thr
            # Ищем с самого начала (от 0 с)
            self.t_gas_thr = None
            for i in range(1, len(self.dTg_dt_values)):
                if self.dTg_dt_values[i] >= self.R_thr:
                    self.t_gas_thr = self.time[i]
                    break

            # t_inerc_diff — момент, когда скорость нагрева ЭЛЕМЕНТА достигает порога R_thr
            # (реальное время срабатывания извещателя с учётом тепловой инерции)
            self.t_inerc_diff = None
            for i in range(1, len(self.dTu_dt_values)):
                if self.dTu_dt_values[i] >= self.R_thr:
                    self.t_inerc_diff = self.time[i]
                    break

            # t_por_diff — момент достижения пороговой скорости нагрева ГАЗА
            # (используется для отображения в поле tT_result_output)
            self.t_por_diff = self.t_gas_thr

            self.x_mark_dTu = self.t_inerc_diff
            self.y_mark_dTu = self.dTu_dt_values[
                np.argmin(np.abs(self.time - self.t_inerc_diff))] if self.t_inerc_diff is not None else None

            # Маркер для газового порога (для графика)
            self.x_mark_dTg = self.t_gas_thr
            self.y_mark_dTg = self.dTg_dt_values[
                np.argmin(np.abs(self.time - self.t_gas_thr))] if self.t_gas_thr is not None else None

            # Критическое время газа — для совместимости с базовым классом
            self.critical_time_gas = self.t_por_diff

            # Отладочный вывод
            max_dTg_dt = max(self.dTg_dt_values) if self.dTg_dt_values else 0
            max_dTu_dt = max(self.dTu_dt_values) if self.dTu_dt_values else 0
            print(f"[DEBUG] Max dTg/dt = {max_dTg_dt*60:.4f} °C/мин, Max dTu/dt = {max_dTu_dt*60:.4f} °C/мин, Порог = {self.R_thr*60:.4f} °C/мин")
            print(f"[DEBUG] t_gas_thr = {self.t_gas_thr}, t_inerc_diff = {self.t_inerc_diff}")

            # Вывод результатов
            self.hu_output.setText(f"{self.hu:.4f}")
            self.theta_output.setText(f"{self.theta:.4f}")
            self.tmax_output.setText(f"{self.tmax:.4f}")
            self.alpha_output.setText(f"{self.alpha:.7f}")
            self.tT_result_output.setText(
                f"{self.t_por_diff:.2f}" if self.t_por_diff is not None else "N/A (газ не достиг порога)")
            self.t_result_output.setText(
                f"{self.t_inerc_diff:.2f}" if self.t_inerc_diff is not None else "N/A (элемент не достиг порога)")

            # Авто-установка верхнего предела
            activation_time = self.t_inerc_diff if self.t_inerc_diff is not None else self.tmax
            if activation_time is not None:
                self.t_max_auto = int(activation_time) + 1
                self.t_max_input.setText(f"{self.t_max_auto}")
            else:
                self.t_max_auto = self.t_max_default

            self.has_results = True
            self.generate_plot()
            return True

        except ValueError as ve:
            QMessageBox.warning(self, "Ошибка ввода",
                              f"Пожалуйста, введите допустимые положительные числа!\n{ve}")
            self.has_results = False
            return False
        except ZeroDivisionError:
            QMessageBox.warning(self, "Ошибка расчёта",
                              "Деление на ноль. Проверьте входные параметры.")
            self.has_results = False
            return False
        except Exception as e:
            QMessageBox.critical(self, "Критическая ошибка",
                               f"Произошла непредвиденная ошибка: {type(e).__name__}: {e}")
            self.has_results = False
            return False

    # -----------------------------------------------------------------------
    # Отчёт для дифференциального теплового извещателя
    # -----------------------------------------------------------------------
    def _generate_report_content(self, plot_filename):
        dt_max = float(self.dt_input.text())
        dt_min = 0.1
        t_max_report = float(self.t_max_input.text())
        t_min_report = float(self.t_min_input.text())
        activation_time = self.t_por_diff if self.t_por_diff is not None else None

        time_points = self._generate_adaptive_time_grid(
            t_min_report, t_max_report, activation_time, dt_max, dt_min)

        Tu_interp = []
        T_gas_interp = []
        Tu_current = self.Tu_0

        for i, t in enumerate(time_points):
            T_gas = self.gas_temperature(t)
            T_gas_interp.append(T_gas)
            if i == 0:
                Tu_interp.append(Tu_current)
            else:
                t_prev = time_points[i - 1]
                dt = t - t_prev
                t_span = np.linspace(t_prev, t, max(2, int(dt / 0.01) + 1))
                tu_sol = odeint(self.sprinkler_sensor_temp, Tu_current, t_span,
                               args=(self.gas_temperature,))
                Tu_current = tu_sol[-1, 0]
                Tu_interp.append(Tu_current)

        Tu_interp = np.array(Tu_interp)
        T_gas_interp = np.array(T_gas_interp)
        u_values = [self.u_dynamic(T) for T in T_gas_interp]
        dTu_dt_values = []
        for i, t in enumerate(time_points):
            T = T_gas_interp[i]
            Tu = Tu_interp[i]
            if T < self.Tu_0:
                dTu_dt = 0
            else:
                u = u_values[i]
                dTu_dt = (np.sqrt(u) + self.C_param) / self.RTI * (T - Tu)
            dTu_dt_values.append(dTu_dt)

        # Аналитическая производная температуры газов для отчёта
        dTg_dt_values = [self.dTg_dt_analytic(t) for t in time_points]

        R_thr_per_min = self.R_thr * 60  # Для отображения в отчёте в °C/мин

        report = []

        # ===================================================================
        # ЗАГОЛОВОК
        # ===================================================================
        report.append("# **Расчёт времени срабатывания дифференциального теплового пожарного извещателя**\n")

        # ===================================================================
        # 1. ИСХОДНЫЕ ДАННЫЕ
        # ===================================================================
        report.append("**1. Исходные данные**\n")
        report.append("Расчёт выполняется на основе входных параметров, которые характеризуют геометрию помещения, пожароопасные свойства горючей нагрузки и технические характеристики дифференциального теплового пожарного извещателя. Геометрические параметры помещения определяют условия распространения конвективного потока продуктов горения и формирования теплового потока под потолочным перекрытием. Свойства горючей нагрузки задают динамику развития пожара и интенсивность тепловыделения. Характеристики извещателя описывают его тепловую инерционность и порог срабатывания по скорости прогрева.\n")
        report.append("| **Параметр** | **Обозначение** | **Значение** | **Ед. изм.** |")
        report.append("|-----------|-------------|----------|----------|")
        report.append(f"| Площадь помещения с очагом пожара | $F_{{пом}}$ | {self.Fpom:.2f} | м² |")
        report.append(f"| Высота помещения | $H_{{пом}}$ | {self.Hpom:.2f} | м |")
        report.append(f"| Низшая теплота сгорания | $HRR$ | {self.HRR:.3f} | МДж/кг |")
        report.append(f"| Линейная скорость распространения пламени | $v$ | {self.v:.4f} | м/с |")
        report.append(f"| Удельная массовая скорость выгорания | $\\psi_{{уд}}$ | {self.psi_yd:.4f} | кг/(с·м²) |")
        report.append(f"| Размер ячейки извещателя | $C_s$ | {self.Cs:.2f} | м |")
        report.append(f"| Расстояние между извещателями | $L$ | {self.L:.2f} | м |")
        report.append(f"| Коэффициент облучённости | $\\varepsilon$ | {self.epsilon:.2f} | – |")
        report.append(f"| Коэффициент, характеризующий отношение поверхности горючей нагрузки к площади помещения | $k$ | {self.k:.0f} | – |")
        report.append(f"| Максимальная температура самого теплого периода года | $T_0$ | {self.Tu_0:.2f} | °C |")
        report.append(f"| Критическая скорость прогрева дифф. извещателя | $\\theta_{{thr}}$ | {R_thr_per_min:.2f} | °C/мин |")
        report.append("")

        # ===================================================================
        # 2. РАСЧЁТНЫЕ ПАРАМЕТРЫ
        # ===================================================================
        report.append("## **2. Расчётные (производные) параметры**\n")
        report.append("На основе исходных данных вычисляются промежуточные величины, имеющие самостоятельный физический и геометрический смысл. Данные параметры используются в последующих уравнениях математической модели развития пожара и теплообмена. Каждый расчётный параметр отражает определённую сторону физического процесса и вносит вклад в формирование условий срабатывания дифференциального теплового извещателя.\n")

        report.append("**2.1. Высота расположения извещателя**\n")
        report.append("Высота $h_u$ определяет вертикальную позицию термочувствительного элемента дифференциального теплового извещателя относительно уровня пола. Извещатель размещается на потолочном перекрытии, однако его чувствительный элемент отстоит от поверхности потолка на величину размера ячейки $C_s$, что обусловлено конструктивным исполнением монтажного узла. Высота расположения вычисляется как разность высоты помещения и размера ячейки.\n")
        report.append("$$")
        report.append(f"h_u = H_{{пом}} - C_s = {self.Hpom:.2f} - {self.Cs:.2f} = {self.hu:.4f} \\text{{ м}}")
        report.append("$$\n")
        report.append("Физический смысл параметра $h_u$ заключается в том, что он задаёт высоту формирования теплового потока от продуктов горения, поднимающихся от очага пожара под действием архимедовой силы. С увеличением высоты установки возрастает протяжённость пути газового потока от источника тепловыделения до чувствительного элемента. На этом пути происходит эжекция окружающего воздуха в конвективную колонну, что приводит к снижению температуры газового потока. Кроме того, более высокое расположение извещателя увеличивает время прохождения газов от очага до зоны обнаружения, что вносит дополнительную задержку в процесс срабатывания.\n")

        report.append("**2.2. Угловой коэффициент**\n")
        report.append("Угловой коэффициент $\\theta$ характеризует геометрическое соотношение между горизонтальным расстоянием до соседнего извещателя и высотой расположения чувствительного элемента. Параметр определяется как арктангенс отношения расстояния между извещателями к высоте.\n")
        report.append("$$")
        report.append(f"\\theta = \\arctan\\left(\\frac{{L}}{{h_u}}\\right) = \\arctan\\left(\\frac{{{self.L:.2f}}}{{{self.hu:.4f}}}\\right) = {self.theta:.6f} \\text{{ рад}} = {np.degrees(self.theta):.4f}°")
        report.append("$$\n")
        report.append("Геометрический смысл угла $\\theta$ состоит в задании направления от данного извещателя до соседнего в вертикальной плоскости. Данный параметр влияет на угловую структуру теплового излучения, достигающего чувствительного элемента, и определяет телесный угол, в пределах которого извещатель воспринимает радиационный поток от очага пожара. При малых значениях угла извещатель расположен высоко относительно расстояния между соседними приборами, что снижает плотность теплового потока на его поверхность.\n")

        report.append("**2.3. Время охвата пожара**\n")
        report.append("Время $t_{{max}}$ соответствует моменту, когда фронт пламени достигает границ расчётной площади горючей нагрузки. На начальной стадии пожара площадь горения растёт по закону круга, где радиус равен произведению линейной скорости распространения пламени на время. После достижения границ площади горение переходит в квазистационарный режим с постоянной мощностью тепловыделения. Время охвата определяется из условия равенства площади круга расчётной площади горючей нагрузки.\n")
        report.append("$$")
        report.append(f"t_{{max}} = \\sqrt{{\\frac{{k \\cdot F_{{пом}}}}{{\\pi \\cdot v^2}}}} = \\sqrt{{\\frac{{{self.k:.2f} \\cdot {self.Fpom:.2f}}}{{\\pi \\cdot {self.v:.4f}^2}}}} = {self.tmax:.4f} \\text{{ с}}")
        report.append("$$\n")
        report.append("Данный параметр разделяет две фазы развития пожара. До момента $t_{{max}}$ мощность тепловыделения растёт квадратично со временем, поскольку площадь горения увеличивается пропорционально квадрату радиуса распространения пламени. После достижения $t_{{max}}$ вся доступная горючая нагрузка в пределах расчётной площади оказывается охваченной пламенем, и мощность пожара стабилизируется. Коэффициент $k$ учитывает отношение поверхности горючей нагрузки к площади помещения и позволяет корректировать расчётную площадь с учётом реального распределения горючих материалов.\n")

        report.append("**2.4. Эквивалентный диаметр очага**\n")
        report.append("Эквивалентный диаметр $d$ представляет собой диаметр круга, площадь которого равна площади помещения с очагом пожара. Данный параметр используется при расчёте коэффициента пропускания атмосферы и характеризует масштаб очага горения.\n")
        report.append("$$")
        report.append(f"d = \\sqrt{{\\frac{{4 \\cdot F_{{пом}}}}{{\\pi}}}} = \\sqrt{{\\frac{{4 \\cdot {self.Fpom:.2f}}}{{\\pi}}}} = {self.d:.4f} \\text{{ м}}")
        report.append("$$\n")
        report.append("Введение эквивалентного диаметра позволяет привести помещение произвольной формы к круговой симметрии, что упрощает моделирование радиационного теплообмена и ослабления теплового потока в газовой среде.\n")

        report.append("**2.5. Коэффициент пропускания атмосферы**\n")
        report.append("Коэффициент $\\alpha$ характеризует ослабление теплового излучения при прохождении через воздушную среду между очагом пожара и извещателем. Воздушная среда не является абсолютно прозрачной для теплового излучения, поскольку часть энергии поглощается и рассеивается молекулами водяного пара, углекислого газа, взвешенными частицами сажи и аэрозолями, образующимися при горении. Ослабление излучения описывается экспоненциальной зависимостью, аналогичной закону Бугера-Ламберта-Бера в оптике.\n")
        report.append("$$")
        report.append(f"\\alpha = 10^{{-4}} \\cdot \\exp\\left(-7 \\cdot 10^{{-4}} \\cdot (L - 0.5 \\cdot d)\\right) = {self.alpha:.7f}")
        report.append("$$\n")
        report.append("Коэффициент $\\alpha$ входит в экспоненту ослабления $e^{{-\\alpha h_u}}$, определяющую долю теплового излучения, достигающего чувствительного элемента извещателя. С увеличением расстояния между очагом и извещателем, а также с ростом задымлённости среды интенсивность излучения на поверхности датчика снижается. В условиях развитого пожара концентрация сажевых частиц в газовом потоке существенно возрастает, что усиливает поглощение и переизлучение тепловой энергии газовой средой.\n")

        report.append("**2.6. Параметры модели RTI-C**\n")
        report.append("Модель RTI-C расширяет классическую модель индекса инерционности RTI, добавляя учёт теплопотерь от чувствительного элемента в корпус извещателя за счёт теплопроводности. Классическая модель RTI описывает нагрев чувствительного элемента исключительно конвективным теплообменом с газовым потоком, тогда как модель RTI-C учитывает дополнительный канал теплоотвода через конструктивные элементы извещателя.\n")
        report.append("Индекс инерционности RTI является основной характеристикой тепловой инерционности чувствительного элемента и определяется экспериментально производителем извещателя. Для расчёта принято среднее значение, полученное усреднением характеристик ряда стандартных тепловых пожарных извещателей.\n")
        report.append("$$")
        report.append(f"RTI = {self.RTI:.4f} \\text{{ }} (\\text{{м/с}})^{{1/2}}, \\quad C = {self.C_param:.4f} \\text{{ }} (\\text{{м/с}})^{{1/2}}")
        report.append("$$\n")
        report.append("Индекс инерционности RTI определяет скорость теплового отклика чувствительного элемента. Повышенное значение RTI соответствует более медленному прогреву датчика при заданной разности температур между газовой средой и материалом чувствительного элемента. Данный параметр выступает в роли постоянной времени в динамической модели теплообмена и характеризует временную задержку реакции извещателя на изменение температуры окружающей среды.\n")
        report.append("Коэффициент теплопотерь $C$ количественно описывает отток тепла от нагревающегося элемента через корпус извещателя за счёт теплопроводности. Чем массивнее корпус и чем лучше тепловой контакт между чувствительным элементом и конструкцией извещателя, тем выше значение данного коэффициента и тем медленнее нагревается датчик. Размерность коэффициента выбрана для обеспечения размерностной корректности уравнения теплового баланса.\n")

        # ===================================================================
        # 3. МАТЕМАТИЧЕСКАЯ МОДЕЛЬ
        # ===================================================================
        report.append("## **3. Математическая модель расчёта времени срабатывания дифференциального теплового пожарного извещателя**\n")
        report.append("Математическая модель представляет собой систему взаимосвязанных уравнений, описывающих физику развития пожара, конвективный теплообмен между газовым потоком и чувствительным элементом извещателя, а также условие срабатывания дифференциального теплового датчика. Модель учитывает динамику роста мощности пожара, формирование температуры газовой среды под потолком, скорость конвективного потока и тепловую инерционность чувствительного элемента. Каждое уравнение модели соответствует определённому этапу процесса обнаружения пожара.\n")

        report.append("**3.1. Тепловая мощность пожара**\n")
        report.append("Тепловая мощность пожара $Q(t)$ представляет собой количество тепловой энергии, выделяющейся в единицу времени в результате горения. Мощность определяется произведением массовой скорости выгорания и низшей теплоты сгорания горючего материала. Массовая скорость выгорания, в свою очередь, равна произведению удельной массовой скорости $\\psi_{{уд}}$ на текущую площадь горения $S(t)$, которая на начальной стадии пожара растёт по закону круга с радиусом $vt$.\n")
        report.append("$$")
        report.append(f"Q(t) = HRR \\cdot \\psi_{{уд}} \\cdot \\pi \\cdot v^2 \\cdot t^2 \\cdot n, \\quad t < t_{{max}}")
        report.append("$$\n")
        report.append("Коэффициент полноты сгорания $n = 0.93$ учитывает, что не вся горючая нагрузка выгорает полностью. Часть вещества может не прореагировать вследствие недостатка кислорода, неполного перемешивания горючих газов с окислителем или иных пожародинамических факторов. Данный коэффициент получен экспериментально для типичных условий развития пожара в помещении.\n")
        report.append("После достижения временем $t_{{max}}$ фронт пламени охватывает всю расчётную площадь горючей нагрузки, и мощность тепловыделения выходит на постоянный уровень.\n")
        report.append("$$")
        report.append(f"Q(t) = HRR \\cdot \\psi_{{уд}} \\cdot \\pi \\cdot v^2 \\cdot t_{{max}}^2 \\cdot n, \\quad t \\geq t_{{max}}")
        report.append("$$\n")
        report.append("Размерность произведения исходных величин имеет вид МДж/кг · кг/(с·м²) · м² = МДж/с, что соответствует мегаваттам. Перевод в киловатты осуществляется умножением на 1000, что учтено в функции расчёта тепловой мощности.\n")

        report.append("**3.2. Температура газовой среды под потолком (корреляция Томаса-Хинкли)**\n")
        report.append("Температура газов $T(t)$ под потолком помещения определяется с использованием эмпирической корреляции Томаса-Хинкли, которая связывает превышение температуры над фоновым уровнем с мощностью пожара и высотой расположения извещателя.\n")
        report.append("$$")
        report.append(r"T(t) = T_0 + 16.9 \cdot \frac{Q(t)^{2/3}}{h_u^{5/3}}")
        report.append("$$\n")
        report.append("При развитии очага горения продукты сгорания, нагретые до высокой температуры, поднимаются вверх под действием архимедовой силы и формируют конвективную колонну. По мере подъёма в колонну эжектируется окружающий воздух, что приводит к увеличению массового расхода газов и одновременному снижению их температуры. Достигнув потолочного перекрытия, газовый поток растекается в горизонтальном направлении, образуя под потолком прогретый слой дыма. Температурное состояние данного слоя определяется балансом между энергией, поступающей от очага, и интенсивностью теплообмена с окружающим пространством.\n")
        report.append("Показатель степени две трети при мощности $Q$ в числителе обусловлен турбулентным режимом конвективного течения. При турбулентной конвекции рост энерговыделения сопровождается существенно более медленным повышением температуры, чем при ламинарном режиме. Эмпирический множитель 16.9 получен из обработки экспериментальных данных для свободных турбулентных конвективных струй. Показатель пять третьих при высоте $h_u$ в знаменателе отражает закономерность геометрического расширения восходящего потока и увеличения массового расхода эжектированного воздуха по мере удаления от источника тепловыделения.\n")

        report.append("**3.3. Скорость газового потока (архимедова модель)**\n")
        report.append("Скорость восходящего конвективного потока $u(t)$ определяется разностью плотностей горячего и холодного воздуха. Из уравнения состояния идеального газа следует, что при постоянном давлении плотность обратно пропорциональна абсолютной температуре. Разность плотностей создаёт подъёмную силу, которая ускоряет газ в вертикальном направлении.\n")
        report.append("$$")
        report.append(r"u(t) = \sqrt{2 \cdot g \cdot h_u \cdot \frac{T(t) - T_0}{T_0 + 273.15}}")
        report.append("$$\n")
        report.append("Данная формула выводится из равенства кинетической энергии единицы массы газа работе подъёмной силы на высоте $h_u$ и аналогична формуле Торричелли для скорости истечения жидкости из отверстия. В отличие от гидравлической формулы Торричелли, где движущей силой является разность давлений, в данном случае источником движения служит разность плотностей, обусловленная разностью температур. Ускорение свободного падения $g = 9.81$ м/с² выступает источником движущей силы конвекции.\n")
        report.append("Температура $T(t)$ подставляется в абсолютную шкалу Кельвина путём прибавления 273.15 к значению в градусах Цельсия, поскольку отношение температур в уравнении состояния идеального газа имеет физический смысл исключительно для абсолютной шкалы. В случае, когда температура газа не превышает фоновую, скорость восходящего потока принимается равной нулю ввиду отсутствия подъёмной силы и, как следствие, конвективного течения.\n")

        report.append("**3.4. Дифференциальное уравнение нагрева термочувствительного элемента (модель RTI-C)**\n")
        report.append("Изменение температуры термочувствительного элемента дифференциального теплового извещателя $T_e(t)$ описывается модифицированным дифференциальным уравнением первого порядка, учитывающим как конвективный нагрев от газового потока, так и теплопотери в корпус извещателя за счёт теплопроводности.\n")
        report.append("$$")
        report.append(r"\frac{dT_e}{dt} = \frac{\sqrt{u} + C}{RTI} \cdot (T_g - T_e)")
        report.append("$$\n")
        report.append("Разность температур $(T_g - T_e)$ представляет собой движущую силу процесса теплопередачи. Чем выше температура газа относительно температуры элемента, тем интенсивнее его нагрев. Данное соотношение является линейной аппроксимацией конвективного теплообмена, корректной при малых значениях числа Био, когда температурными градиентами внутри самого чувствительного элемента можно пренебречь.\n")
        report.append("Сумма $\\sqrt{u} + C$ в числителе образует обобщённый коэффициент теплопередачи. Слагаемое $\\sqrt{u}$ описывает конвективный нагрев от газового потока. Коэффициент теплоотдачи при вынужденной конвекции пропорционален квадратному корню из критерия Рейнольдса, который, в свою очередь, пропорционален скорости потока. Следовательно, интенсивность теплопередачи возрастает с увеличением скорости обтекания чувствительного элемента горячими газами. Слагаемое $C$ описывает дополнительный эффективный коэффициент, учитывающий теплопотери в корпус извещателя за счёт теплопроводности. Часть тепла, полученного элементом от газа, отводится через конструкцию извещателя в окружающую среду, что замедляет нагрев.\n")
        report.append("Индекс инерционности RTI находится в знаменателе, поскольку возрастание тепловой инерции материала, определяемой теплоёмкостью, плотностью и геометрией чувствительного элемента, замедляет его нагрев. В модель введено ограничение, согласно которому при температуре газа ниже фоновой производная принимается равной нулю. Данное условие обеспечивает физическую корректность, поскольку в условиях пожара термочувствительный элемент не может охлаждаться ниже начальной температуры окружающей среды.\n")

        report.append("**3.5. Условие срабатывания дифференциального извещателя**\n")
        report.append("Принцип действия дифференциального теплового пожарного извещателя основан на реакции на скорость изменения температуры окружающей газовой среды. В отличие от максимального теплового извещателя, который срабатывает при достижении абсолютной температуры порогового значения, дифференциальный извещатель реагирует на интенсивность нарастания температуры. Это обеспечивает более раннее обнаружение пожара на начальной стадии, когда абсолютная температура ещё не достигла порога срабатывания максимального датчика, но скорость прогрева уже представляет опасность.\n")
        report.append("Однако вследствие тепловой инерции чувствительного элемента его собственная скорость нагрева отстаёт от скорости нагрева газовой среды. Газ реагирует на изменение условий теплообмена практически мгновенно, тогда как чувствительный элемент, обладая конечной теплоёмкостью и теплопроводностью, требует времени для перестройки своего температурного поля. Это запаздывание приводит к тому, что реальное время срабатывания извещателя превышает момент, когда газовая среда достигает пороговой скорости прогрева.\n")
        report.append("В расчёте различают два ключевых момента времени. Момент $t_{{пор}}$ соответствует первому превышению скоростью нагрева газа $dT_g/dt$ порогового значения $\\theta_{{thr}}$. Данный момент характеризует потенциал обнаружения пожара идеальным извещателем с нулевой тепловой инерцией. Момент $t_{{обн}}^{{инерц}}$ соответствует достижению пороговой скорости нагрева самим чувствительным элементом $dT_e/dt$, рассчитанной по модели RTI-C. Этот момент представляет реальное время срабатывания извещателя с учётом его тепловой инерционности и теплопотерь в корпус.\n")
        report.append("Пороговое значение скорости прогрева задаётся в градусах Цельсия в минуту.\n")
        report.append("$$")
        report.append(f"\\frac{{dT}}{{dt}} > \\theta_{{thr}} = {R_thr_per_min:.2f} \\text{{ °C/мин}} = {self.R_thr:.6f} \\text{{ °C/с}}")
        report.append("$$\n")
        report.append("Поскольку чувствительный элемент нагревается медленнее газовой среды вследствие тепловой инерции, характеризуемой индексом RTI, и теплопотерь в корпус, описываемых коэффициентом $C$, всегда выполняется неравенство $t_{{обн}}^{{инерц}} \\geq t_{{пор}}$. Разница между этими моментами времени характеризует запаздывание срабатывания, обусловленное теплоёмкостью чувствительного элемента и конструктивными особенностями извещателя.\n")

        report.append("**3.6. Аналитическая производная температуры газов**\n")
        report.append("Скорость нагрева газовой среды $dT_g/dt$ вычисляется аналитическим дифференцированием корреляции Томаса-Хинкли по времени. Такой подход обеспечивает высокую точность расчёта производной и исключает численные артефакты, возникающие при конечно-разностном дифференцировании на дискретной временной сетке.\n")
        report.append("$$")
        report.append(r"\frac{dT_g}{dt} = 16.9 \cdot \frac{2}{3} \cdot Q(t)^{-1/3} \cdot \frac{dQ}{dt} \cdot \frac{1}{h_u^{5/3}}")
        report.append("$$\n")
        report.append("Производная тепловой мощности по времени на стадии роста пожара равна удвоенному произведению всех множителей, входящих в выражение для $Q(t)$, с заменой $t^2$ на $t$. После достижения $t_{{max}}$ мощность стабилизируется, и её производная обращается в нуль.\n")
        report.append("$$")
        report.append(r"\frac{dQ}{dt} = 2 \cdot HRR \cdot \psi_{уд} \cdot \pi \cdot v^2 \cdot t \cdot n, \quad t < t_{max}")
        report.append("$$\n")
        report.append("На стадии стационарного горения при $t \\geq t_{{max}}$ производная $dQ/dt$ равна нулю, что соответствует постоянной мощности тепловыделения.\n")

        report.append("**3.7. Численный метод решения**\n")
        report.append("Дифференциальное уравнение нагрева термочувствительного элемента интегрируется численно с применением метода обратных разностных формул BDF. Данный метод относится к классу неявных многошаговых схем и обладает свойством A-устойчивости, что обеспечивает устойчивость решения при интегрировании жёстких систем обыкновенных дифференциальных уравнений. Жёсткость возникает вблизи момента срабатывания извещателя, где производная $dT_e/dt$ претерпевает резкие изменения.\n")
        report.append("Порядок точности метода адаптивно выбирается от единицы до пятёрки на основе локальной оценки ошибки, что обеспечивает оптимальное соотношение точности и вычислительных затрат. Шаг интегрирования также адаптируется автоматически. Он уменьшается на участках с высокой скоростью изменения температуры и увеличивается в квазистационарных режимах.\n")
        report.append(f"Численное решение получено на временном интервале от нуля до {t_max_report:.0f} с с автоматическим адаптивным шагом дискретизации в диапазоне от {dt_min} с до {dt_max} с.\n")

        # ===================================================================
        # 4. ЧИСЛЕННОЕ РЕШЕНИЕ
        # ===================================================================
        report.append("## 4. Численное решение уравнений\n")
        report.append(f"Ниже приведены детальные вычисления для каждой точки временной сетки. Шаг интегрирования $\\Delta t$ адаптируется автоматически. Он уменьшается вблизи момента срабатывания извещателя для повышения точности расчёта и увеличивается на квазистационарных участках, где скорость изменения параметров невелика. Для каждой точки временной сетки вычисляются тепловая мощность пожара, температура газовой среды, скорость конвективного потока, скорость нагрева газа и скорость нагрева термочувствительного элемента.\n")

        prev_t_report = t_min_report
        activated = False

        for i in range(len(time_points)):
            t = time_points[i]
            T = T_gas_interp[i]
            Tu = Tu_interp[i]
            u = u_values[i]
            dTu_dt = dTu_dt_values[i]
            dTg_dt = dTg_dt_values[i]
            dt_current = t - prev_t_report if i > 0 else 0
            prev_t_report = t

            # Проверяем срабатывание
            if dTu_dt >= self.R_thr and not activated:
                activated = True

            if activated:
                report.append(f"### 4.{i+1}. Момент времени $t = {t:.2f}$ с (шаг $\\Delta t = {dt_current:.2f}$ с)\n")

                q_val = self.q_func(t)
                Q_val = self.heat_release_rate(t)
                report.append("Тепловая мощность пожара:\n")
                report.append("$$")
                report.append(f"Q({t:.2f}) = {Q_val:.4f} \\text{{ кВт}}")
                report.append("$$\n")

                report.append("Температура газовой среды:\n")
                report.append("$$")
                report.append(f"T({t:.2f}) = {T:.4f} \\text{{ °C}}")
                report.append("$$\n")

                T_amb_K = self.Tu_0 + 273.15
                T_K = T + 273.15
                delta_T = T_K - T_amb_K
                report.append("Скорость газового потока:\n")
                report.append("$$")
                if delta_T > 0:
                    report.append(f"u({t:.2f}) = {u:.4f} \\text{{ м/с}}")
                else:
                    report.append(f"u({t:.2f}) = 0 \\text{{ м/с}}")
                report.append("$$\n")

                report.append("Скорость нагрева газовой среды:\n")
                report.append("$$")
                report.append(f"\\frac{{dT_g}}{{dt}}\\bigg|_{{t={t:.2f}}} = {dTg_dt:.6f} \\text{{ °C/с}} = {dTg_dt * 60:.4f} \\text{{ °C/мин}}")
                report.append("$$\n")

                report.append("Скорость нагрева термочувствительного элемента:\n")
                report.append("$$")
                if T >= self.Tu_0:
                    report.append(f"\\frac{{dT_e}}{{dt}}\\bigg|_{{t={t:.2f}}} = {dTu_dt:.6f} \\text{{ °C/с}} = {dTu_dt * 60:.4f} \\text{{ °C/мин}}")
                else:
                    report.append(f"\\frac{{dT_e}}{{dt}}\\bigg|_{{t={t:.2f}}} = 0 \\text{{ °C/с}}")
                report.append("$$\n")
                report.append(f"**✅ СРАБАТЫВАНИЕ** – скорость нагрева термочувствительного элемента превысила порог $\\theta_{{thr}} = {R_thr_per_min:.2f}$ °C/мин. Расчёт прекращён.\n")
                break

            report.append(f"### 4.{i+1}. Момент времени $t = {t:.2f}$ с (шаг $\\Delta t = {dt_current:.2f}$ с)\n")

            q_val = self.q_func(t)
            Q_val = self.heat_release_rate(t)
            report.append("Тепловая мощность пожара:\n")
            report.append("$$")
            report.append(f"Q({t:.2f}) = {Q_val:.4f} \\text{{ кВт}}")
            report.append("$$\n")

            report.append("Температура газовой среды:\n")
            report.append("$$")
            report.append(f"T({t:.2f}) = {T:.4f} \\text{{ °C}}")
            report.append("$$\n")

            T_amb_K = self.Tu_0 + 273.15
            T_K = T + 273.15
            delta_T = T_K - T_amb_K
            report.append("Скорость газового потока:\n")
            report.append("$$")
            if delta_T > 0:
                report.append(f"u({t:.2f}) = {u:.4f} \\text{{ м/с}}")
            else:
                report.append(f"u({t:.2f}) = 0 \\text{{ м/с}}")
            report.append("$$\n")

            report.append("Скорость нагрева газовой среды:\n")
            report.append("$$")
            report.append(f"\\frac{{dT_g}}{{dt}}\\bigg|_{{t={t:.2f}}} = {dTg_dt:.6f} \\text{{ °C/с}} = {dTg_dt * 60:.4f} \\text{{ °C/мин}}")
            report.append("$$\n")

            report.append("Скорость нагрева термочувствительного элемента:\n")
            report.append("$$")
            if T >= self.Tu_0:
                report.append(f"\\frac{{dT_e}}{{dt}}\\bigg|_{{t={t:.2f}}} = {dTu_dt:.6f} \\text{{ °C/с}} = {dTu_dt * 60:.4f} \\text{{ °C/мин}}")
            else:
                report.append(f"\\frac{{dT_e}}{{dt}}\\bigg|_{{t={t:.2f}}} = 0 \\text{{ °C/с}}")
            report.append("$$\n")

        # ===================================================================
        # 5. ТАБЛИЦА РЕЗУЛЬТАТОВ
        # ===================================================================
        report.append("## **5. Сводная таблица результатов**\n")
        report.append("| **Время, с** | **Шаг $\\Delta t$, с** | **$T$ газов, °C** | **$T_e$ извещателя, °C** | **$u$, м/с** | **$dT_g/dt$, °C/мин** | **$dT_e/dt$, °C/мин** | **Статус** |")
        report.append("|----------|-----------|-------------|-------------------|---------|--------------|--------------|--------|")

        prev_t = t_min_report
        activated_in_table = False

        for i, t in enumerate(time_points):
            T = T_gas_interp[i]
            Tu = Tu_interp[i]
            u = u_values[i]
            dTu_dt = dTu_dt_values[i]
            dTg_dt = dTg_dt_values[i]
            dt_current = t - prev_t if i > 0 else 0
            prev_t = t

            if dTu_dt >= self.R_thr and not activated_in_table:
                status = "✅ СРАБАТЫВАНИЕ"
                activated_in_table = True
                report.append(f"| {t:.2f} | {dt_current:.2f} | {T:.4f} | {Tu:.4f} | {u:.4f} | {dTg_dt * 60:.4f} | {dTu_dt * 60:.4f} | {status} |")
                break

            status = ""
            report.append(f"| {t:.2f} | {dt_current:.2f} | {T:.4f} | {Tu:.4f} | {u:.4f} | {dTg_dt * 60:.4f} | {dTu_dt * 60:.4f} | {status} |")

        report.append("")

        # ===================================================================
        # 6. РЕЗУЛЬТАТЫ РАСЧЕТА
        # ===================================================================
        report.append("## 6. Результаты расчета\n")

        tpor_str = f"{self.t_por_diff:.2f}" if self.t_por_diff is not None else "N/A"
        tiner_str = f"{self.t_inerc_diff:.2f}" if self.t_inerc_diff is not None else "N/A"

        report.append(f"**Критическая скорость прогрева** $\\theta_{{thr}} = {R_thr_per_min:.2f}$ °C/мин ($= {self.R_thr:.6f}$ °C/с)\n")

        if self.t_por_diff is not None and self.t_inerc_diff is not None:
            delta_t = self.t_inerc_diff - self.t_por_diff
            report.append(f"**Время достижения пороговой скорости нагрева среды** $t_{{пор}} = {tpor_str}$ с\n")
            report.append(f"**Время обнаружения с учётом инерции элемента** $t_{{обн}}^{{инерц}} = {tiner_str}$ с\n")
            report.append(f"**Запаздывание срабатывания** $\\Delta t = t_{{обн}}^{{инерц}} - t_{{пор}} = {delta_t:.2f}$ с\n\n")
        else:
            report.append(f"**Время срабатывания дифф. извещателя** $t_{{пор}} = {tpor_str}$ с, $t_{{обн}}^{{инерц}} = {tiner_str}$ с\n\n")

        report.append("Согласно пункту 8 Приложения 11 Методики МЧС №1140:\n")
        report.append("$$")
        report.append(r"t_{АУПТ} = t_{пор} + t_{инерц}^{АУПТ} + t_{задерж}^{АУПТ}")
        report.append("$$\n")

        if self.t_por_diff is not None and self.t_inerc_diff is not None:
            delta_t = self.t_inerc_diff - self.t_por_diff
            report.append("Подставляя результаты численного расчёта, получаем следующее выражение для времени срабатывания.\n")
            report.append("$$")
            report.append(f"t_{{АУПТ}} = {self.t_por_diff:.2f} + {delta_t:.2f} + 0 = {self.t_inerc_diff:.2f} \\text{{ с}}")
            report.append("$$\n")
            report.append(
                f"Процесс срабатывания дифференциального теплового извещателя развивается следующим образом. "
                f"С момента возникновения очага пожара скорость нагрева газовой среды под потолком монотонно возрастает "
                f"по мере увеличения мощности тепловыделения. Квадратичный рост мощности на начальной стадии пожара "
                f"обусловливает ускоренное повышение температуры газов, и скорость нагрева достигает порогового значения "
                f"$\\theta_{{thr}} = {R_thr_per_min:.2f}$ °C/мин через $t_{{пор}} = {self.t_por_diff:.2f}$ с от начала развития пожара. "
                f"Данный момент времени соответствует обнаружению пожара идеальным извещателем с нулевой тепловой инерцией.\n\n")
            report.append(
                f"Термочувствительный элемент реального извещателя реагирует на изменение температуры газовой среды "
                f"с запаздыванием, обусловленным его тепловой инерционностью и теплопотерями в корпус конструкции. "
                f"Индекс инерционности $RTI = {self.RTI:.4f}$ (м/с)$^{{1/2}}$ характеризует теплоёмкость и геометрические "
                f"параметры чувствительного элемента, а коэффициент теплопотерь $C = {self.C_param:.4f}$ (м/с)$^{{1/2}}$ "
                f"описывает отток тепла через корпус извещателя. Вследствие этих факторов скорость нагрева самого элемента "
                f"$dT_e/dt$ отстаёт от скорости нагрева газа $dT_g/dt$ и достигает порогового значения "
                f"$\\theta_{{thr}} = {R_thr_per_min:.2f}$ °C/мин только через $t_{{обн}}^{{инерц}} = {self.t_inerc_diff:.2f}$ с.\n\n")
            report.append(
                f"Разность между моментом достижения пороговой скорости газовой средой и моментом срабатывания "
                f"чувствительного элемента составляет $\\Delta t = {delta_t:.2f}$ с. Эта величина характеризует "
                f"запаздывание срабатывания, обусловленное исключительно тепловой инерционностью извещателя. "
                f"Чем больше индекс RTI и коэффициент теплопотерь C, тем значительнее запаздывание и тем дольше "
                f"извещатель реагирует на развитие пожара.\n\n")

            report.append("С учётом технологической задержки на срабатывание для различных уровней обеспечения время начала эвакуации определяется следующим образом.\n")
            report.append("$$")
            tneh_f1 = self.t_inerc_diff + 60
            tneh_f2_f5 = self.t_inerc_diff + 30
            report.append(f"t_{{н.э.}}^{{Ф1}} = t_{{АУПТ}} + 60 = {self.t_inerc_diff:.2f} + 60 = {tneh_f1:.2f} \\text{{ с}}")
            report.append("$$\n")
            report.append("$$")
            report.append(f"t_{{н.э.}}^{{Ф2-Ф5}} = t_{{АУПТ}} + 30 = {self.t_inerc_diff:.2f} + 30 = {tneh_f2_f5:.2f} \\text{{ с}}")
            report.append("$$\n")
            report.append(
                f"Технологическая задержка для дифференциальных тепловых извещателей принимается равной нулю, "
                f"поскольку срабатывание происходит непосредственно при достижении пороговой скорости нагрева "
                f"чувствительного элемента без дополнительных задержек на обработку сигнала.\n")
        else:
            report.append("Не удалось определить время срабатывания. Скорость прогрева не достигает "
                          f"порогового значения $\\theta_{{thr}} = {R_thr_per_min:.2f}$ °C/мин на заданном временном интервале.\n")

        # ===================================================================
        # 7. ГРАФИК
        # ===================================================================
        if plot_filename is not None:
            report.append("## **7. График скорости прогрева**\n")
            report.append(f"![]({plot_filename})\n")
            report.append(f"*Рисунок 1 – Зависимость скоростей прогрева газа ($dT_g/dt$, зелёный пунктир) и термочувствительного элемента ($dT_e/dt$, чёрная сплошная) от времени. Левая ось – скорость прогрева, °C/мин. Красная кривая – температура газов (правая ось, °C). Синяя пунктирная горизонтальная линия – порог срабатывания $\\theta_{{thr}} = {R_thr_per_min:.2f}$ °C/мин. Зелёный квадрат ■ – момент $t_{{пор}}$ (газ достиг порога). Синий круг ● – момент $t_{{обн}}^{{инерц}}$ (элемент достиг порога, срабатывание извещателя).*\n")

        # ===================================================================
        # 8. ВЫВОД
        # ===================================================================
        report.append("## **8. Вывод**\n")
        if self.t_por_diff and self.t_inerc_diff:
            delta_t = self.t_inerc_diff - self.t_por_diff
            report.append(
                f"На основании проведённого численного решения дифференциального уравнения теплопередачи "
                f"с использованием модели RTI-C установлено, что время обнаружения пожара дифференциальным "
                f"тепловым извещателем с учётом тепловой инерции чувствительного элемента составляет "
                f"**{self.t_inerc_diff:.2f} с**.\n\n")
            report.append(
                f"Скорость нагрева газовой среды под потолком помещения достигает порогового значения "
                f"$\\theta_{{thr}} = {R_thr_per_min:.2f}$ °C/мин через **{self.t_por_diff:.2f} с** от начала развития пожара. "
                f"Этот момент времени соответствует мгновенному обнаружению пожара гипотетическим извещателем "
                f"с нулевой тепловой инерцией, который реагирует на изменение температуры газовой среды без "
                f"какого-либо запаздывания.\n\n")
            report.append(
                f"Термочувствительный элемент реального дифференциального теплового извещателя обладает конечной "
                f"тепловой инерционностью, характеризуемой индексом $RTI = {self.RTI:.4f}$ (м/с)$^{{1/2}}$, "
                f"и теряет часть тепла через корпус конструкции, что описывается коэффициентом "
                f"$C = {self.C_param:.4f}$ (м/с)$^{{1/2}}$. Вследствие этих факторов скорость нагрева элемента "
                f"$dT_e/dt$ отстаёт от скорости нагрева газа $dT_g/dt$ и достигает порогового значения "
                f"$\\theta_{{thr}} = {R_thr_per_min:.2f}$ °C/мин через **{self.t_inerc_diff:.2f} с**. "
                f"Запаздывание срабатывания составляет **{delta_t:.2f} с** и полностью определяется тепловой "
                f"инерционностью чувствительного элемента и теплопотерями в корпус извещателя.\n\n")
            report.append(
                f"Полное время срабатывания автоматической установки пожаротушения складывается из времени "
                f"достижения пороговой скорости нагрева газовой средой и дополнительного времени, необходимого "
                f"для прогрева чувствительного элемента до той же пороговой скорости. Технологическая задержка "
                f"для дифференциальных тепловых извещателей отсутствует.\n")
        else:
            report.append("В ходе расчёта не удалось определить время срабатывания. Возможно, скорость прогрева не достигает порогового значения на заданном временном интервале.\n")

        report.append("\n*Расчёт выполнен в соответствии с пунктами 3 и 5 Приложения 11 Методики МЧС №1140.*\n")
        return "\n".join(report)



# ============================================================================
# ГЛАВНОЕ ОКНО – QTabWidget + общие кнопки
# ============================================================================
class SprinklerCalcApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Tu v0.7.0")
        self.setMinimumSize(1400, 800)

        # Icon Ochka
        current_directory = os.path.dirname(__file__)
        parent_directory = os.path.abspath(os.path.join(current_directory, os.pardir))
        icon_path = os.path.join(parent_directory, '.gitpics', 'tu.ico')
        if os.path.isfile(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        # Создаём вкладки
        self.sprinkler_tab = SprinklerTabWidget()
        self.maxthermo_tab = MaxThermoTabWidget()
        self.diffthermo_tab = DiffThermoTabWidget()

        self.tab_widget = QTabWidget()
        self.tab_widget.addTab(self.sprinkler_tab, "Расчёт для спринклера")
        self.tab_widget.addTab(self.maxthermo_tab, "Расчёт для макс. теплового извещателя")
        self.tab_widget.addTab(self.diffthermo_tab, "Расчёт для дифф. теплового извещателя")
        self.tab_widget.currentChanged.connect(self._on_tab_changed)

        # Общие кнопки
        self.calculate_button = QPushButton("Рассчитать")
        self.calculate_button.setStyleSheet(self._get_button_style())
        self.calculate_button.clicked.connect(self._on_calculate)

        self.save_plot_button = QPushButton("Сохранить изображение графика")
        self.save_plot_button.setStyleSheet(self._get_button_style())
        self.save_plot_button.clicked.connect(self._on_save_plot)
        self.save_plot_button.setEnabled(False)

        self.export_report_button = QPushButton("Вывести отчёт (MarkDown)")
        self.export_report_button.setStyleSheet(self._get_button_style())
        self.export_report_button.clicked.connect(self._on_export_report)
        self.export_report_button.setEnabled(False)

        self.export_report_docx_button = QPushButton("Вывести отчёт (DOCX)")
        self.export_report_docx_button.setStyleSheet(self._get_button_style())
        self.export_report_docx_button.clicked.connect(self._on_export_report_docx)
        self.export_report_docx_button.setEnabled(False)

        button_layout = QHBoxLayout()
        button_layout.setContentsMargins(0, 0, 0, 0)
        button_layout.setSpacing(20)
        button_layout.addWidget(self.calculate_button)
        button_layout.addWidget(self.save_plot_button)
        button_layout.addWidget(self.export_report_button)
        button_layout.addWidget(self.export_report_docx_button)

        # Компоновка
        central_widget = QWidget()
        main_layout = QVBoxLayout(central_widget)
        main_layout.addWidget(self.tab_widget)
        main_layout.addLayout(button_layout)
        self.setCentralWidget(central_widget)

        # Status bar
        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)
        self.statusBar.showMessage("Готово к расчёту")

    def _get_button_style(self):
        return """
            QPushButton {
                background-color: #bae6fd;
                color: #0369a1;
                border: none;
                border-radius: 5px;
                padding: 10px 15px;
                font-weight: bold;
                font-size: 14px;
                min-width: 120px;
            }
            QPushButton:hover {
                background-color: #7dd3fc;
            }
            QPushButton:pressed {
                background-color: #0284c7;
                color: white;
            }
            QPushButton:disabled {
                background-color: #e2e8f0;
                color: #94a3b8;
            }
        """

    def _get_active_tab(self):
        return self.tab_widget.currentWidget()

    def _update_button_states(self):
        tab = self._get_active_tab()
        self.save_plot_button.setEnabled(tab.has_results)
        self.export_report_button.setEnabled(tab.has_results)
        self.export_report_docx_button.setEnabled(tab.has_results)

    def _on_tab_changed(self, index):
        self._update_button_states()

    def _on_calculate(self):
        tab = self._get_active_tab()
        success = tab.calculate()
        if success:
            self.statusBar.showMessage("Расчёт завершён успешно.")
        else:
            self.statusBar.showMessage("Ошибка при расчёте.")
        self._update_button_states()

    def _on_save_plot(self):
        tab = self._get_active_tab()
        tab.save_plot()

    def _on_export_report(self):
        tab = self._get_active_tab()
        tab.export_report()

    def _on_export_report_docx(self):
        tab = self._get_active_tab()
        tab.export_report_docx()


# ============================================================================
# АВТОРЫ
# Дипова Н.Г.
#
# ЗАМЕЧАНИЯ
# Субачев С.В.
# Умаханов У.В.
# @midnignt_express
#
# КЛАССЫ, АБСТРАКЦИЯ и UI
# Дипова Н.Г.
#
# РАЗБИВКА, РЕДАКТУРА, ТЕКСТ ОТЧЕТА и КОММЕНТАРИИ
# Умаханов У.В.
# ----------------------------------------------------------------------------
#                               FIREGOAWAY NPO.
# ============================================================================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    window = SprinklerCalcApp()
    window.show()
    sys.exit(app.exec())
