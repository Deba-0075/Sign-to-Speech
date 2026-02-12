import cv2
import mediapipe as mp
import numpy as np
import joblib
import time
import threading
import tkinter as tk
from PIL import Image, ImageTk
import pyttsx3

# LOAD MODEL

model = joblib.load("gesture_landmark_model.pkl")
label_map = np.load("label_map.npy", allow_pickle=True).item()
reverse_map = {v: k for k, v in label_map.items()}

with open("words_alpha.txt", "r") as f:
    words_list = [line.strip().lower() for line in f]

# MEDIAPIPE INIT

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# GUI SETUP

root = tk.Tk()
root.title("Real-Time Sign Language Recognition")
root.geometry("1000x800")
root.config(bg="#1e1e2e")

video_frame = tk.Label(root, bg="#1e1e2e")
video_frame.pack(pady=10)

output_var = tk.StringVar()
output_label = tk.Label(
    root,
    textvariable=output_var,
    font=("Consolas", 20),
    fg="#00ffcc",
    bg="#1e1e2e",
    wraplength=900,
    justify="left"
)
output_label.pack(pady=10)

suggestion_frame = tk.Frame(root, bg="#1e1e2e")
suggestion_frame.pack(pady=5)

# GLOBAL VARIABLES

running = False
cap = None
prev_letter = ""
start_time = 0
output_text = ""
engine = pyttsx3.init()
engine.setProperty("rate", 150)

# WORD SUGGESTIONS

def update_suggestions(prefix):
    for widget in suggestion_frame.winfo_children():
        widget.destroy()

    if not prefix:
        return

    prefix = prefix.lower()
    suggestions = []

    for word in words_list:
        if word.startswith(prefix):
            suggestions.append(word)
            if len(suggestions) == 5:
                break

    for word in suggestions:
        btn = tk.Button(
            suggestion_frame,
            text=word,
            font=("Arial", 12),
            bg="#00ffcc",
            fg="black",
            command=lambda w=word: complete_word(w)
        )
        btn.pack(side="left", padx=5)

def complete_word(word):
    global output_text
    words = output_text.strip("_").split("_")
    if words:
        words[-1] = word
        output_text = "_".join(words)
    else:
        output_text = word

    output_var.set(f"Recognized Text: {output_text}")
    update_suggestions("")

# PREDICTION THREAD

def predict_loop():
    global running, cap, prev_letter, start_time, output_text

    # Change index if needed (0 or 1)
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

    while running and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image = cv2.flip(frame, 1)
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = hands.process(img_rgb)

        landmark_list = []
        current_letter = "?"

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks[:2]:
                mp_draw.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                for lm in hand_landmarks.landmark:
                    landmark_list.extend([lm.x, lm.y, lm.z])

            while len(landmark_list) < 126:
                landmark_list.extend([0.0, 0.0, 0.0])

            if len(landmark_list) == 126:
                prediction = model.predict([landmark_list])[0]
                current_letter = reverse_map.get(prediction, "?")

                if current_letter != "?":
                    if current_letter == prev_letter:
                        if time.time() - start_time >= 1.2:
                            if current_letter == "SPACE":
                                output_text += "_"
                            else:
                                output_text += current_letter

                            prefix = output_text.strip("_").split("_")[-1]
                            root.after(0, lambda p=prefix: update_suggestions(p))
                            start_time = time.time()
                    else:
                        prev_letter = current_letter
                        start_time = time.time()

        cv2.putText(image, f"Letter: {current_letter}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.putText(image, f"Output: {output_text}", (10, 450),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        imgtk = ImageTk.PhotoImage(image=img)

        root.after(0, lambda imgtk=imgtk: update_gui(imgtk))

    if cap:
        cap.release()

def update_gui(imgtk):
    video_frame.imgtk = imgtk
    video_frame.configure(image=imgtk)
    output_var.set(f"Recognized Text: {output_text}")

# BUTTON FUNCTIONS

def start_recognition():
    global running, output_text
    if not running:
        running = True
        output_text = ""
        update_suggestions("")
        threading.Thread(target=predict_loop, daemon=True).start()

def stop_recognition():
    global running
    running = False

def backspace_output():
    global output_text
    if output_text:
        output_text = output_text[:-1]
        output_var.set(f"Recognized Text: {output_text}")
        prefix = output_text.strip("_").split("_")[-1]
        update_suggestions(prefix)

def clear_output():
    global output_text
    output_text = ""
    output_var.set("Recognized Text: ")
    update_suggestions("")

def speak_text():
    if output_text:
        engine.say(output_text.replace("_", " "))
        engine.runAndWait()

# BUTTON LAYOUT (GRID STYLE)

button_frame = tk.Frame(root, bg="#1e1e2e")
button_frame.pack(pady=20, fill="x", padx=40)

button_frame.columnconfigure(0, weight=1)
button_frame.columnconfigure(1, weight=1)

btn_start = tk.Button(button_frame, text="✅ Start",
                      command=start_recognition,
                      bg="#f7cbb4", fg="black",
                      font=("Arial", 14), height=1)
btn_start.grid(row=0, column=0, padx=5, pady=5, sticky="ew")

btn_stop = tk.Button(button_frame, text="🚫 Stop",
                     command=stop_recognition,
                     bg="#f7cbb4", fg="black",
                     font=("Arial", 14), height=1)
btn_stop.grid(row=0, column=1, padx=10, pady=10, sticky="ew")

btn_back = tk.Button(button_frame, text="⌫ Backspace",
                     command=backspace_output,
                     bg="#f7cbb4", fg="black",
                     font=("Arial", 14), height=1)
btn_back.grid(row=1, column=0, padx=10, pady=10, sticky="ew")

btn_speak = tk.Button(button_frame, text="🔊 Speak",
                      command=speak_text,
                      bg="#f7cbb4", fg="black",
                      font=("Arial", 14), height=1)
btn_speak.grid(row=1, column=1, padx=10, pady=10, sticky="ew")

btn_clear = tk.Button(button_frame, text="🧹 Clear",
                      command=clear_output,
                      bg="#f54747", fg="black",
                      font=("Arial", 14), height=1)
btn_clear.grid(row=2, column=0, columnspan=2,
               padx=10, pady=15, sticky="ew")

root.mainloop()