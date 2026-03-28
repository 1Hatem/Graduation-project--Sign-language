import os
import pickle
import cv2
import numpy as np
import mediapipe as mp
import pyttsx3
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Dictionary of Arabic letters for display (optional reference)
ARABIC_LETTERS = {
    'أ': 'Alef', 'ب': 'Beh', 'ت': 'Teh', 'ث': 'Theh', 'ج': 'Jeem',
    'ح': 'Hah', 'خ': 'Khah', 'د': 'Dal', 'ذ': 'Thal', 'ر': 'Reh',
    'ز': 'Zain', 'س': 'Seen', 'ش': 'Sheen', 'ص': 'Sad', 'ض': 'Dad',
    'ط': 'Tah', 'ظ': 'Zah', 'ع': 'Ain', 'غ': 'Ghain', 'ف': 'Feh',
    'ق': 'Qaf', 'ك': 'Kaf', 'ل': 'Lam', 'م': 'Meem', 'ن': 'Noon',
    'ه': 'Heh', 'و': 'Waw', 'ي': 'Yeh', 'لا': 'Laa', 'ال': 'Al'
}

def train_arabic_model():
    """Train a model to recognize Arabic sign language using folder names as labels"""
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)
    
    data_dir = './data'
    data = []
    labels = []
    
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        print(f"Data directory created: {data_dir}")
        print("Please add images of hand signs in subfolders named after the signs (e.g., 'Alef', 'Beh').")
        return
    
    print("Scanning data directory...")
    for letter_dir in os.listdir(data_dir):
        letter_path = os.path.join(data_dir, letter_dir)
        if not os.path.isdir(letter_path):
            continue
        
        # Use the folder name directly as the label
        label = letter_dir
        print(f"Processing folder: {letter_dir} with label: {label}")
        
        for img_file in os.listdir(letter_path):
            img_path = os.path.join(letter_path, img_file)
            img = cv2.imread(img_path)
            
            if img is None:
                print(f"Error reading image: {img_path}")
                continue
                
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)
            
            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                x_ = [lm.x for lm in hand_landmarks.landmark]
                y_ = [lm.y for lm in hand_landmarks.landmark]
                
                data_aux = []
                for lm in hand_landmarks.landmark:
                    data_aux.append(lm.x - min(x_))
                    data_aux.append(lm.y - min(y_))
                
                if len(data_aux) == 42:
                    data.append(data_aux)
                    labels.append(label)
                    print(f"Added data from {img_path}")
            else:
                print(f"No hand landmarks detected in {img_path}")
    
    if not data:
        print("No data found for training! Check folder names and image content.")
        return
    
    print(f"Total data points collected: {len(data)}")
    
    with open('arabic_data.pickle', 'wb') as f:
        pickle.dump({'data': data, 'labels': labels}, f)
    
    X = np.array(data, dtype=np.float32)
    y = np.array(labels)
    
    unique_labels = np.unique(y)
    print(f"Unique labels found: {unique_labels}")
    if len(unique_labels) < 2:
        print("Error: Data must contain at least two different classes!")
        return
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=True, stratify=y
    )
    
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f'Model accuracy: {accuracy * 100:.2f}%')
    
    with open('arabic_model.p', 'wb') as f:
        pickle.dump({'model': model}, f)
    
    print("Model trained successfully and saved as 'arabic_model.p'!")

def arabic_sign_language_detector():
    """Real-time Arabic sign language detector"""
    try:
        with open('arabic_model.p', 'rb') as f:
            model_dict = pickle.load(f)
    except FileNotFoundError:
        print("Model file 'arabic_model.p' not found! Please train the model first.")
        return
    
    model = model_dict['model']
    
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
    
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5
    )
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot access the camera!")
        return
    
    predicted_text = ""
    last_prediction = None
    same_count = 0
    THRESHOLD = 15
    
    while True:
        try:
            ret, frame = cap.read()
            if not ret:
                print("Error reading frame from camera!")
                break
                
            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)
            
            cv2.putText(frame, f"Text: {predicted_text}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            instructions = "Clear: C | Speak: S | Exit: Q"
            cv2.putText(frame, instructions, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 1)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp.solutions.drawing_styles.get_default_hand_landmarks_style(),
                        mp.solutions.drawing_styles.get_default_hand_connections_style()
                    )
                    
                    x_ = [lm.x for lm in hand_landmarks.landmark]
                    y_ = [lm.y for lm in hand_landmarks.landmark]
                    
                    data_aux = []
                    for lm in hand_landmarks.landmark:
                        data_aux.append(lm.x - min(x_))
                        data_aux.append(lm.y - min(y_))
                    
                    if len(data_aux) == 42:
                        prediction = model.predict([np.array(data_aux)])[0]
                        
                        if prediction == last_prediction:
                            same_count += 1
                        else:
                            same_count = 0
                            last_prediction = prediction
                        
                        if same_count == THRESHOLD:
                            if prediction.lower() == 'del' and predicted_text:
                                predicted_text = predicted_text[:-1]
                            elif prediction.lower() == 'space':
                                predicted_text += ' '
                            else:
                                # Map to Arabic letter for display if desired
                                arabic_char = next((k for k, v in ARABIC_LETTERS.items() if v.lower() == prediction.lower()), prediction)
                                predicted_text += arabic_char
                            same_count = 0
                        
                        text_x = int(min(x_) * frame.shape[1]) - 10
                        text_y = int(min(y_) * frame.shape[0]) - 10
                        cv2.putText(frame, prediction, (text_x, text_y),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            cv2.imshow('Arabic Sign Language Detector', frame)
            
            key = cv2.waitKey(1)
            if key & 0xFF == ord('q'):
                break
            elif key & 0xFF == ord('c'):
                predicted_text = ""
            elif key & 0xFF == ord('s') and predicted_text:
                engine.say(predicted_text)
                engine.runAndWait()
                
        except KeyboardInterrupt:
            print("Detector stopped by user.")
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    try:
        print("1. Train the model")
        print("2. Run the sign language detector")
        print("3. Exit")
        
        choice = input("Please select an option: ")
        if choice == '1':
            train_arabic_model()
        elif choice == '2':
            arabic_sign_language_detector()
        else:
            print("Goodbye!")
    except KeyboardInterrupt:
        print("Program stopped by user.")