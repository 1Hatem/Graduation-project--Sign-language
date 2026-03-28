import os
import pickle
import cv2
import numpy as np
import pyttsx3
import mediapipe as mp
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from PIL import Image, ImageDraw, ImageFont  # For Arabic text rendering
import arabic_reshaper  # For Arabic text shaping
from bidi.algorithm import get_display  # For bidirectional text layout

# ==============================
# CONFIGURATION
# ==============================
DATASET_PATH = './data'  # Path to Arabic sign dataset
DATA_PICKLE = 'data.pickle'
MODEL_FILE = 'model.p'
USE_ARABIC = True  # Enable Arabic mode
ARABIC_FONT = 'arial.ttf'  # Font supporting Arabic characters

# ==============================
# TRAINING SECTION (Arabic dataset required)
# ==============================
if not os.path.exists(MODEL_FILE):
    print("Training model with Arabic dataset...")
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

    data = []
    labels = []
    
    # Traverse Arabic dataset directories
    for class_dir in os.listdir(DATASET_PATH):
        class_path = os.path.join(DATASET_PATH, class_dir)
        if not os.path.isdir(class_path):
            continue
            
        for img_file in os.listdir(class_path):
            img_path = os.path.join(class_path, img_file)
            img = cv2.imread(img_path)
            if img is None:
                continue
                
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)
            data_details = []
            
            if results.multi_hand_landmarks:
                x_ = []
                y_ = []
                for hand_landmarks in results.multi_hand_landmarks:
                    for landmark in hand_landmarks.landmark:
                        x_.append(landmark.x)
                        y_.append(landmark.y)
                
                min_x, min_y = min(x_), min(y_)
                for hand_landmarks in results.multi_hand_landmarks:
                    for landmark in hand_landmarks.landmark:
                        data_details.append(landmark.x - min_x)
                        data_details.append(landmark.y - min_y)
                
                if len(data_details) == 42:
                    data.append(data_details)
                    labels.append(class_dir)  # Arabic character as label

    # Save processed data
    with open(DATA_PICKLE, 'wb') as f:
        pickle.dump({'data': data, 'labels': labels}, f)

    # Load data and train model
    data_dict = pickle.load(open(DATA_PICKLE, 'rb'))
    data = np.asarray(data_dict['data'])
    labels = np.asarray(data_dict['labels'])

    x_train, x_test, y_train, y_test = train_test_split(
        data, labels, test_size=0.2, shuffle=True, stratify=labels
    )
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)

    # Save model
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump({'model': model}, f)

# ==============================
# ARABIC TEXT RENDERING FUNCTIONS
# ==============================
def draw_arabic_text(image, text, position, font_size=24):
    """Render Arabic text on image using PIL"""
    # Convert OpenCV image to PIL
    img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    try:
        font = ImageFont.truetype(ARABIC_FONT, font_size)
    except IOError:
        font = ImageFont.load_default()
    
    # Process Arabic text
    reshaped_text = arabic_reshaper.reshape(text)
    bidi_text = get_display(reshaped_text)
    
    # Draw text
    draw.text(position, bidi_text, font=font, fill=(255, 0, 0))
    
    # Convert back to OpenCV
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

# ==============================
# RECOGNITION SECTION
# ==============================
# Initialize TTS with Arabic support
try:
    engine = pyttsx3.init()
    # Configure Arabic voice if available
    for voice in engine.getProperty('voices'):
        if 'arabic' in voice.id.lower() or 'ar_' in voice.id.lower():
            engine.setProperty('voice', voice.id)
            break
except RuntimeError as e:
    print(f"TTS initialization error: {e}")
    engine = None

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
hands = mp_hands.Hands(static_image_mode=False, min_detection_confidence=0.3)

# Load model
model_dict = pickle.load(open(MODEL_FILE, 'rb'))
model = model_dict['model']

predicted_string = ""
last_predicted_char = None
same_char_counter = 0
CHAR_THRESHOLD = 10

cap = cv2.VideoCapture(0)

while True:
    data_aux = []
    x_ = []
    y_ = []

    ret, frame = cap.read()
    if not ret:
        break

    H, W, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style())

            # Collect landmarks
            for landmark in hand_landmarks.landmark:
                x_.append(landmark.x)
                y_.append(landmark.y)

            # Normalize coordinates
            min_x = min(x_)
            min_y = min(y_)
            for landmark in hand_landmarks.landmark:
                data_aux.append(landmark.x - min_x)
                data_aux.append(landmark.y - min_y)

        # Prediction
        if len(data_aux) == 42:
            prediction = model.predict([np.asarray(data_aux)])
            predicted_character = prediction[0]

            # Stabilization logic
            if predicted_character == last_predicted_char:
                same_char_counter += 1
            else:
                same_char_counter = 0
                last_predicted_char = predicted_character

            # Update string
            if same_char_counter == CHAR_THRESHOLD:
                if predicted_character == 'DEL' and predicted_string:
                    predicted_string = predicted_string[:-1]  # Remove last character
                elif predicted_character == 'SPACE':
                    predicted_string += ' '
                elif predicted_character not in ['NOTHING', 'DEL']:
                    predicted_string += predicted_character

            # Visualization
            x1 = int(min_x * W) - 10
            y1 = int(min_y * H) - 10
            x2 = int(max(x_) * W) - 10
            y2 = int(max(y_) * H) - 10
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
            
            # Display current character with Arabic support
            if USE_ARABIC and predicted_character not in ['SPACE', 'DEL', 'NOTHING']:
                reshaped_char = arabic_reshaper.reshape(predicted_character)
                bidi_char = get_display(reshaped_char)
                cv2.putText(frame, bidi_char, (x1, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)
            else:
                cv2.putText(frame, predicted_character, (x1, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)
    
    # Display accumulated text with Arabic rendering
    if USE_ARABIC and predicted_string:
        frame = draw_arabic_text(frame, f"النص: {predicted_string}", (10, 30), 20)
    else:
        cv2.putText(frame, f"Text: {predicted_string}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)
    
    # Display commands
    cv2.putText(frame, "الأوامر: 's'=تحدث, 'c'=امسح, 'q'=اخرج", (10, 60), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1, cv2.LINE_AA)

    cv2.imshow('Arabic Sign Language Recognition', frame)
    key = cv2.waitKey(1)
    
    # Command handling
    if key & 0xFF == ord('s') and predicted_string and engine:
        try:
            engine.say(predicted_string)
            engine.runAndWait()
        except Exception as e:
            print(f"TTS Error: {e}")
    elif key & 0xFF == ord('c'):  # Clear text
        predicted_string = ""
        same_char_counter = 0
        last_predicted_char = None
    elif key & 0xFF == ord('q'):  # Quit
        break

cap.release()
cv2.destroyAllWindows()