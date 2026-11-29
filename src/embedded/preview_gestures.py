"""Локальный предпросмотр SSD1306-паттернов без подключения OLED/I2C."""
import tkinter as tk
import time

from patterns import GESTURE_PATTERNS, ROBOEYES_OPEN, ROBOEYES_CLOSED
from PIL import Image, ImageTk

SCREEN_SIZE = (128, 64)
SCALE = 5
GESTURES = ("stop", "rock", "palm", "one", "like", "four", "dislike", "roboeyes")


def make_frame(name: str) -> Image.Image:
    """Создаёт кадр предпросмотра исключительно из HEX-паттерна."""
    if name == "roboeyes":
        # Та же временная логика моргания, что и в OLEDController.
        is_blinking = (time.time() % 2.5) < 0.15
        hex_data = ROBOEYES_CLOSED if is_blinking else ROBOEYES_OPEN
        screen = Image.frombytes("1", SCREEN_SIZE, bytes.fromhex(hex_data))
    else:
        # Жесты хранятся как 64x64 и размещаются по центру экрана 128x64.
        icon = Image.frombytes("1", (64, 64), bytes.fromhex(GESTURE_PATTERNS[name]))
        screen = Image.new("1", SCREEN_SIZE, 0)
        screen.paste(icon, (32, 0))

    # Увеличение без сглаживания сохраняет форму пикселей OLED.
    return screen.convert("L").point(
        lambda pixel: 255 if pixel else 0
    ).resize(
        (SCREEN_SIZE[0] * SCALE, SCREEN_SIZE[1] * SCALE),
        Image.Resampling.NEAREST
    )


class GesturePreview:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.index = 0
        self.image_label = tk.Label(root, bg="black", bd=0)
        self.image_label.pack(padx=20, pady=(20, 8))
        self.name_label = tk.Label(root, font=("TkDefaultFont", 14))
        self.name_label.pack(pady=(0, 12))
        controls = tk.Label(root, text="← / →: переключить   Пробел: пауза/продолжить   Esc: выход")
        controls.pack(padx=12, pady=(0, 16))
        root.bind("<Left>", lambda _event: self.show(self.index - 1))
        root.bind("<Right>", lambda _event: self.show(self.index + 1))
        root.bind("<space>", self.toggle)
        root.bind("<Escape>", lambda _event: root.destroy())
        self.paused = False
        self.photo = None
        self.show(0)
        self.root.after(50, self.tick)

    def show(self, index: int):
        self.index = index % len(GESTURES)
        name = GESTURES[self.index]
        self.photo = ImageTk.PhotoImage(make_frame(name))
        self.image_label.configure(image=self.photo)
        self.name_label.configure(text=f"{name} — экран 128×64")

    def toggle(self, _event=None):
        self.paused = not self.paused
        if not self.paused:
            self.tick()

    def tick(self):
        if not self.paused:
            current_name = GESTURES[self.index]
            if current_name == "roboeyes":
                # Частое обновление нужно только для отображения моргания.
                self.show(self.index)
                self.root.after(50, self.tick)
            else:
                self.show(self.index + 1)
                self.root.after(5000, self.tick)


def main():
    root = tk.Tk()
    root.title("SSD1306 — предпросмотр жестов")
    root.resizable(False, False)
    GesturePreview(root)
    root.mainloop()


if __name__ == "__main__":
    main()
